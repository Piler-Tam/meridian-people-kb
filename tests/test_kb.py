import json
import sqlite3
from collections import Counter
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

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
    assert employee.json() == {"status": "insufficient", "message": INSUFFICIENT, "claims": [], "citations": []}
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
    documents = {(chunk.audience, chunk.document_id) for chunk in chunks}
    assert Counter(role for role, _ in documents) == {"employee": 12, "hr": 4}
    dev = load_cases(Path("data/eval/dev.jsonl"))
    heldout = load_cases(Path("data/eval/heldout.jsonl"))
    assert len(dev) == 10
    assert Counter(case.expected for case in heldout) == {"answered": 18, "insufficient": 6, "restricted": 6}
    assert not {case.question for case in dev} & {case.question for case in heldout}
    for case in dev + heldout:
        accessible = {(c.document_id, c.section) for c in chunks if c.audience == "employee" or case.role == "hr"}
        assert all((label.document_id, label.section) in accessible for label in case.support), case.id


def test_retrieval_only_metrics_have_no_refusal_score(models_and_index):
    models, index = models_and_index
    case = load_cases(Path("data/eval/heldout.jsonl"))[0]
    row = evaluate_case(Rag(index, models), case, "dense", retrieval_only=True)
    stats = summarize([row])
    assert stats["recall_at_5"] == 0
    assert stats["refusal_rate"] is None and stats["errors"] == 0
