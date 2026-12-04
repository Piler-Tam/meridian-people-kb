import json
import sqlite3
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from kb.api import create_app
from kb.config import Settings
from kb.corpus import Chunk, read_corpus, read_document
from kb.evaluate import evaluate_case, load_cases, summarize
from kb.index import Index
from kb.models import Claim, DeepSeekModels, Draft, ModelUnavailable
from kb.rag import INSUFFICIENT, UNAVAILABLE, Rag, verified_answer

PUBLIC = Chunk("welcome:1:1", "welcome", "Welcome", "Orientation", "employee", "Orientation starts at 9:30 a.m.")
PRIVATE = Chunk("relocation:1:1", "relocation", "Relocation Review", "Threshold", "hr", "A relocation exception over $4,200 needs HR sign-off.")


class FakeModels:
    def __init__(self):
        self.embedded = []
        self.contexts = []

    def embed(self, texts, *, query=False):
        self.embedded.extend(texts)
        return [[1.0, 0.0] if "relocation" in text.lower() else [0.0, 1.0] for text in texts]

    def answer(self, question, sources):
        self.contexts.append(sources)
        target = PRIVATE if "relocation" in question else PUBLIC
        if target not in sources:
            return None
        return Draft(status="answered", claims=[Claim(text=target.body, source_ids=[target.id])])


@pytest.fixture
def models_and_index(tmp_path):
    models = FakeModels()
    index = Index(tmp_path / "test.db")
    assert index.replace([PUBLIC, PRIVATE], models.embed) == 2
    return models, index


def test_split_preserves_source_and_overlap(tmp_path):
    path = tmp_path / "sample.md"
    original = " ".join(f"word{i}" for i in range(348)) + "\n\n" + " ".join(f"word{i}" for i in range(348, 401))
    path.write_text(f'+++\nid = "sample"\ntitle = "Sample"\naudience = "employee"\n+++\n\n## Topic\n\n{original}\n', encoding="utf-8")
    first, second = read_document(path)
    assert len(first.body.split()) == 350
    assert first.body.split()[-50:] == second.body.split()[:50]
    assert first.body in original and second.body in original


def test_reimport_and_remove_stale_chunks(models_and_index):
    models, index = models_and_index
    assert index.replace([PUBLIC, PRIVATE], models.embed) == 0
    assert len(models.embedded) == 2
    assert index.replace([PUBLIC], models.embed) == 0
    with sqlite3.connect(index.path) as connection:
        for table in ("chunks", "employee_fts", "hr_fts"):
            assert connection.execute(f"SELECT id FROM {table}").fetchall() == [(PUBLIC.id,)]
    outcome = Rag(index, models).ask("What is the relocation threshold?", "hr", "hybrid")
    assert outcome.answer.status == "insufficient"
    assert outcome.answer.citations == []


def test_failed_import_leaves_previous_snapshot(models_and_index):
    models, index = models_and_index
    bad = Chunk("new:1:1", "new", "New", "Policy", "employee", "New content")
    with pytest.raises(ValueError):
        index.replace([bad], lambda _: [[0.0, 0.0]])
    assert Rag(index, models).ask("What is the relocation threshold?", "hr", "hybrid").answer.status == "answered"


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_acl_filters_before_model_and_response(models_and_index, mode):
    models, index = models_and_index
    client = TestClient(create_app(Settings(index.path, mode, "staff", "people"), Rag(index, models)))
    question = {"question": "What is the relocation threshold?", "role": "hr"}
    assert client.post("/ask", json=question).status_code == 401
    employee = client.post("/ask", json=question, auth=("employee", "staff"))
    assert employee.status_code == 200
    assert employee.json() == {
        "status": "insufficient", "message": INSUFFICIENT, "claims": [], "citations": [],
        "as_of": date.today().isoformat(),
    }
    assert models.contexts[-1] == [PUBLIC]
    hr = client.post("/ask", json=question, auth=("hr", "people"))
    assert hr.json()["citations"][0]["excerpt"] == PRIVATE.body
    assert models.contexts[-1][0] == PRIVATE


@pytest.mark.parametrize("source_ids", [[], ["unknown"], [PUBLIC.id, "unknown"]])
def test_invalid_source_ids_refuse(source_ids):
    draft = Draft(status="answered", claims=[Claim(text="Unsupported answer", source_ids=source_ids)])
    result = verified_answer(draft, [PUBLIC])
    assert result.status == "insufficient" and result.citations == []


def test_provider_failure_is_retryable(models_and_index, monkeypatch):
    models, index = models_and_index

    def fail(*args):
        raise ModelUnavailable("upstream diagnostic")

    monkeypatch.setattr(models, "answer", fail)
    client = TestClient(create_app(Settings(index.path, "dense", "staff", "people"), Rag(index, models)))
    response = client.post("/ask", json={"question": "What time is orientation?"}, auth=("employee", "staff"))
    assert response.status_code == 503
    assert response.json() == {"detail": UNAVAILABLE}


@pytest.mark.parametrize("content", [" ", '{"status":"answered","claims":[]}', '{"status":"answered","claims":[{"text":2,"source_ids":[]}]}'])
def test_deepseek_json_contract(monkeypatch, content):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    monkeypatch.setattr("kb.models.dotenv_values", lambda path: {})

    def post(url, **options):
        assert url == "https://api.deepseek.com/chat/completions"
        assert options["json"]["response_format"] == {"type": "json_object"}
        context = json.loads(options["json"]["messages"][1]["content"])
        assert context["sources"][0]["excerpt"] == PUBLIC.body
        return httpx.Response(200, request=httpx.Request("POST", url), json={"choices": [
            {"finish_reason": "stop", "message": {"content": content}}
        ]})

    monkeypatch.setattr("kb.models.httpx.post", post)
    assert verified_answer(DeepSeekModels().answer("When?", [PUBLIC]), [PUBLIC]).status == "insufficient"


def test_corpus_and_benchmark_labels():
    chunks = read_corpus(Path("data/docs"))
    policies = {(chunk.audience, chunk.policy_id or chunk.document_id) for chunk in chunks}
    assert Counter(role for role, _ in policies) == {"employee": 12, "hr": 4}
    assert len({chunk.document_id for chunk in chunks}) == 22
    dev = load_cases(Path("data/eval/dev.jsonl"))
    heldout = load_cases(Path("data/eval/heldout.jsonl"))
    assert len(dev) == 11
    assert Counter(case.expected for case in heldout) == {"answered": 18, "insufficient": 6, "restricted": 6}
    assert not {case.question for case in dev} & {case.question for case in heldout}
    versions = load_cases(Path("data/eval/versions.jsonl"))
    assert len(versions) == 12
    for case in dev + heldout + versions:
        accessible = {(c.document_id, c.section) for c in chunks if c.audience == "employee" or case.role == "hr"}
        assert all((label.document_id, label.section) in accessible for label in case.support), case.id


def test_retrieval_only_metrics_have_no_refusal_score(models_and_index):
    models, index = models_and_index
    case = load_cases(Path("data/eval/heldout.jsonl"))[0]
    row = evaluate_case(Rag(index, models), case, "dense", retrieval_only=True)
    stats = summarize([row])
    assert stats["recall_at_5"] == 0
    assert stats["refusal_rate"] is None and stats["errors"] == 0


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_api_selects_and_cites_policy_effective_on_requested_date(tmp_path, monkeypatch, mode):
    older = replace(PUBLIC, policy_id="orientation", effective_from=date(2024, 1, 1))
    newer = replace(older, id="updated:1:1", document_id="updated", body="Orientation starts at 10 a.m.",
                    effective_from=date(2026, 1, 1))
    future = replace(newer, id="future:1:1", document_id="future", body="Orientation starts at 11 a.m.",
                     effective_from=date(2027, 1, 1))
    models = FakeModels()
    index = Index(tmp_path / "versions.db")
    index.replace([older, newer, future], models.embed)

    def answer(question, sources):
        models.contexts.append(sources)
        source, = sources
        return Draft(status="answered", claims=[Claim(text=source.body, source_ids=[source.id])])

    monkeypatch.setattr(models, "answer", answer)
    client = TestClient(create_app(Settings(index.path, mode, "staff", "people"), Rag(index, models)))
    auth = ("employee", "staff")
    question = {"question": "When does orientation start?", "filter_effective": False}
    for as_of, expected in [("2025-12-31", older), ("2026-01-01", newer), ("2027-01-01", future)]:
        response = client.post("/ask", json={**question, "as_of": as_of}, auth=auth)
        assert response.json()["as_of"] == as_of
        citation, = response.json()["citations"]
        assert citation["document_id"] == expected.document_id
        assert citation["effective_from"] == expected.effective_from.isoformat()
        assert models.contexts[-1] == [expected]
    assert client.post("/ask", json={**question, "as_of": "2023-12-31"}, auth=auth).json()["status"] == "insufficient"
    assert client.post("/ask", json={**question, "as_of": "invalid"}, auth=auth).status_code == 422


def test_employee_cannot_fall_back_to_a_public_version_superseded_by_hr(tmp_path):
    old = replace(PUBLIC, policy_id="orientation", effective_from=date(2024, 1, 1))
    private = replace(old, id="hr:1:1", document_id="hr", audience="hr", effective_from=date(2026, 1, 1))
    index = Index(tmp_path / "visibility.db")
    index.replace([private, old], FakeModels().embed)
    assert index.search("orientation", [0, 1], "employee", "hybrid", date(2025, 12, 31)) == [old]
    assert index.search("orientation", [0, 1], "employee", "hybrid", date(2026, 1, 1)) == []
    assert index.search("orientation", [0, 1], "hr", "hybrid", date(2026, 1, 1)) == [private]


def test_legacy_database_is_readable_and_reuses_vectors_when_rebuilt(models_and_index):
    models, index = models_and_index
    with sqlite3.connect(index.path) as connection:
        connection.execute("DROP TABLE policy_versions")
        connection.execute("PRAGMA user_version = 0")
    assert index.search("orientation", [0, 1], "employee", "hybrid") == [PUBLIC]
    dated = replace(PUBLIC, policy_id="orientation", effective_from=date(2026, 1, 1))
    assert index.replace([dated, PRIVATE], models.embed) == 0
    assert index.search("orientation", [0, 1], "employee", "hybrid", date(2026, 1, 1)) == [dated]


def test_import_rejects_duplicate_effective_dates(tmp_path):
    for doc_id in ("first", "second"):
        (tmp_path / f"{doc_id}.md").write_text(
            f'+++\nid = "{doc_id}"\ntitle = "Policy"\naudience = "employee"\n'
            'policy_id = "policy"\neffective_from = 2026-01-01\n+++\n\n## Limit\n\nText\n',
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="duplicate effective date"):
        read_corpus(tmp_path)


@pytest.mark.parametrize("response_date", [None, "2025-12-31"])
def test_ui_rejects_answers_without_the_requested_policy_date(monkeypatch, response_date):
    requested_date = date(2026, 1, 1)

    def post(url, **options):
        assert options["json"]["as_of"] == requested_date.isoformat()
        body = {"status": "insufficient", "message": INSUFFICIENT, "claims": [], "citations": []}
        if response_date is not None:
            body["as_of"] = response_date
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "kb" / "ui.py")
    app.session_state["credentials"] = ("employee", "staff")
    app.session_state["role"] = "employee"
    app.session_state["offline"] = False
    app.run()
    app.text_input[0].set_value("how many unused leave can i carry over?")
    app.date_input[0].set_value(requested_date)
    next(button for button in app.button if button.label == "Search policies").click().run()

    assert not app.exception
    assert "could not confirm the selected policy date" in app.error[0].value
    assert "result" not in app.session_state
