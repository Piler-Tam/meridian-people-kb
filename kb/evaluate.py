import argparse
import json
import math
import sqlite3
from datetime import date
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Literal, NamedTuple

from pydantic import BaseModel

from kb.config import ANSWER_MODEL, EMBEDDING_MODEL, Role, SearchMode, Settings
from kb.models import ModelUnavailable
from kb.rag import Rag, build_rag

ORIGINAL_BENCHMARK_DATE = date(2026, 12, 2)


class Variant(NamedTuple):
    name: str
    mode: SearchMode
    filter_effective: bool = True


class Support(BaseModel):
    document_id: str
    section: str


class Case(BaseModel):
    id: str
    role: Role
    expected: Literal["answered", "insufficient", "restricted"]
    question: str
    support: list[Support]
    review_note: str
    as_of: date | None = None
    inactive_document_ids: list[str] = []


def load_cases(path: Path) -> list[Case]:
    rows = [Case.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({row.id for row in rows}) != len(rows):
        raise ValueError("Evaluation cases must be nonempty and have unique IDs.")
    if any(bool(row.support) != (row.expected == "answered") for row in rows):
        raise ValueError("Only answerable cases must have supporting sections.")
    return rows


def evaluate_case(
    engine: Rag, case: Case, mode: SearchMode, *, retrieval_only: bool, filter_effective: bool = True,
) -> dict:
    start = perf_counter()
    as_of = case.as_of or ORIGINAL_BENCHMARK_DATE
    result = {"case": case.model_dump(mode="json", exclude_defaults=True), "mode": mode}
    try:
        if retrieval_only:
            retrieved = engine.retrieve(case.question, case.role, mode, as_of, filter_effective=filter_effective)
            answer = None
        else:
            outcome = engine.ask(case.question, case.role, mode, as_of, filter_effective=filter_effective)
            retrieved = outcome.retrieved
            answer = outcome.answer.model_dump(mode="json")
    except (ModelUnavailable, sqlite3.Error) as error:
        return {**result, "error": str(error)}
    latency_ms = round((perf_counter() - start) * 1000, 2)

    result.update(
        latency_ms=latency_ms,
        retrieved=[
            {"id": row.id, "document_id": row.document_id, "section": row.section,
             "effective_from": row.effective_from.isoformat() if row.effective_from else None}
            for row in retrieved
        ],
        answer=answer,
    )
    if case.as_of is not None:
        inactive = set(case.inactive_document_ids)
        result["inactive_docs_in_context"] = sorted(inactive.intersection(row.document_id for row in retrieved))
        result["inactive_docs_cited"] = (
            sorted(inactive.intersection(citation["document_id"] for citation in answer["citations"]))
            if answer is not None else None
        )
    gold = {(row.document_id, row.section) for row in case.support}
    if gold:
        ranks = [(row.document_id, row.section) for row in retrieved]
        result["recall_at_5"] = len(gold.intersection(ranks)) / len(gold)
        result["reciprocal_rank_at_5"] = next((1 / rank for rank, key in enumerate(ranks, start=1) if key in gold), 0)
    return result


def summarize(results: list[dict]) -> dict:
    successful = [row for row in results if "error" not in row]
    latencies = sorted(row["latency_ms"] for row in successful)
    answerable = [row for row in successful if "recall_at_5" in row]
    absent = [row for row in successful if row["answer"] and row["case"]["expected"] != "answered"]

    def refusal_rate(rows: list[dict]) -> float | None:
        return mean(row["answer"]["status"] == "insufficient" for row in rows) if rows else None

    stats = {
        "cases": len(results),
        "errors": len(results) - len(successful),
        "recall_at_5": mean(row["recall_at_5"] for row in answerable) if answerable else None,
        "mrr_at_5": mean(row["reciprocal_rank_at_5"] for row in answerable) if answerable else None,
        "refusal_rate": refusal_rate(absent),
        "missing_policy_refusal_rate": refusal_rate([row for row in absent if row["case"]["expected"] == "insufficient"]),
        "restricted_policy_refusal_rate": refusal_rate([row for row in absent if row["case"]["expected"] == "restricted"]),
        "p50_ms": median(latencies) if latencies else None,
        "p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
    }
    dated = [row for row in successful if "inactive_docs_in_context" in row]
    if dated:
        with_answers = [row for row in dated if row["inactive_docs_cited"] is not None]
        stats.update(
            questions_with_inactive_context=sum(bool(row["inactive_docs_in_context"]) for row in dated),
            responses_with_inactive_citations=(
                sum(bool(row["inactive_docs_cited"]) for row in with_answers) if with_answers else None
            ),
        )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval strategies or measure policy version filtering.")
    parser.add_argument("--split", choices=["dev", "heldout", "versions"], default="heldout")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("var/benchmark.json"))
    options = parser.parse_args()
    try:
        settings = Settings.from_env()
        cases = load_cases(Path("data/eval") / f"{options.split}.jsonl")
        if options.split == "versions" and any(not case.as_of or not case.inactive_document_ids for case in cases):
            raise ValueError("Version cases require a query date and labeled inactive documents.")
        if settings.offline and not options.retrieval_only:
            parser.error("Full evaluation requires DeepSeek. Unset KB_OFFLINE_DEMO to continue.")
        engine = build_rag(settings)
        engine.models.embed(["Warm up the local encoder."], query=True)
    except (OSError, ValueError, ModelUnavailable) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")

    variants = (Variant("unfiltered", "dense", False), Variant("effective_date", "dense")) if options.split == "versions" else (
        Variant("dense", "dense"), Variant("hybrid", "hybrid")
    )
    results = {variant.name: [] for variant in variants}
    for pair, case in enumerate(cases):
        # Alternate execution order to reduce warm-up and cache bias.
        for variant in variants[:: -1 if pair % 2 else 1]:
            results[variant.name].append(evaluate_case(
                engine, case, variant.mode, retrieval_only=options.retrieval_only,
                filter_effective=variant.filter_effective,
            ))

    summary = {name: summarize(rows) for name, rows in results.items()}
    report = {
        "split": options.split,
        "default_as_of": ORIGINAL_BENCHMARK_DATE.isoformat(),
        "variants": {v.name: {"mode": v.mode, "filter_effective": v.filter_effective} for v in variants},
        "embedding_model": EMBEDDING_MODEL,
        "answer_model": None if options.retrieval_only else ANSWER_MODEL,
        "summary": summary,
        "results": results,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    print(f"Case-by-case results: {options.output}")
    if any(stats["errors"] for stats in summary.values()):
        parser.exit(1, "Some cases failed. See the report before interpreting aggregate metrics.\n")


if __name__ == "__main__":
    main()
