# Meridian People · Enterprise Knowledge Base

Meridian People answers questions about a fictional company's HR policies and onboarding. Each answer cites the policy section and shows the verbatim excerpt. The same relocation question produces different results for an employee and an HR reviewer because the server filters the searchable corpus before ranking.

[Watch the original 2:48 walkthrough](demo/walkthrough.mp4) · [Policy-version benchmark](results/policy-versions.json) · [Original DeepSeek benchmark](results/heldout-deepseek.json)

## Run locally

Use Python 3.13 and [uv](https://docs.astral.sh/uv/getting-started/installation/). The first import downloads the FastEmbed ONNX model. The documents and embeddings stay local during indexing. In live mode DeepSeek receives the current question and up to five excerpts the current account can read.

```sh
uv sync --locked
uv run --locked python -m kb.ingest
```

Copy `.env.example` to `.env` and set `DEEPSEEK_API_KEY` to use `deepseek-flash`. For the guided walkthrough, set `KB_OFFLINE_DEMO=1` in `.env`. The walkthrough uses the real BGE and SQLite retrieval pipeline with scripted extractive answers for the questions below. It runs without a DeepSeek account.

Start the API and UI in two terminals in the repository root.

```sh
uv run --locked uvicorn kb.api:app_factory --factory --host 127.0.0.1 --port 8000 --reload --reload-dir kb
```

```sh
uv run --locked streamlit run kb/ui.py --server.address 127.0.0.1
```

Open [the local UI](http://127.0.0.1:8501). The default demo credentials are listed below.

| Role | Username | Password |
| --- | --- | --- |
| Employee | `employee` | `employee-demo` |
| HR | `hr` | `hr-demo` |

Ask **“What is the approval threshold for a relocation exception?”** as each role. The employee receives the same insufficient-evidence message shown for **“Does Meridian offer pet insurance?”**. The HR account receives the threshold and can expand its source. Ask **“What should I complete before my first day?”** as either role for an onboarding answer with a visible citation.

## Try a policy version conflict

Sign in as `employee` and ask **“How many unused leave days can I carry over, and when do they expire?”**. Change **Policies effective on** and submit the same question again. Expand the citation to check the source date.

| Query date | Carryover rule | Source effective from |
| --- | --- | --- |
| 2025-12-31 | Up to eight days, expiring June 30 | 2024-01-01 |
| 2026-01-01 | Up to five days, expiring March 31 | 2026-01-01 |
| 2027-01-01 | Up to six days, expiring April 30 | 2027-01-01 |

Business travel and the HR-only relocation threshold have conflicting editions too. Re-run the import after updating from the original demo to index the six added editions.

## How it works

```mermaid
flowchart LR
    MD[Markdown policies] --> Import[Section chunking and BGE embeddings]
    Import --> DB[(SQLite chunks and role-specific FTS5)]
    UI[Streamlit] --> API[FastAPI authenticates demo account]
    API --> Versions[Select versions effective on the query date]
    DB --> Versions
    Versions --> Search[Rank authorized chunks]
    Search --> Draft[DeepSeek JSON answer]
    Draft --> Verify[Validate citation IDs and attach excerpts]
    Verify --> UI
```

- The index holds **22 documents and 66 chunks across 16 policies**. The import builds a complete snapshot, reuses embeddings for unchanged text and publishes the versions, vectors and FTS changes in one transaction. Removing a Markdown file removes its entries on reimport.
- Each dated edition is a full document with a distinct `id`, a shared `policy_id` and a TOML date such as `effective_from = 2026-01-01`. The latest edition effective on the query date is selected before access checks and ranking. If that edition is HR-only, employee searches cannot fall back to a superseded edition. Undated documents remain usable as before.
- Dense search uses exact cosine ranking with `BAAI/bge-small-en-v1.5`. Hybrid search fuses the top 20 results from each of cosine search and SQLite BM25 with reciprocal rank fusion (`k=60`). The API sends up to five chunks to the answer model. `KB_RETRIEVAL=hybrid` enables that mode for the UI.
- The API derives the role from the local demo credentials. Employee lexical search uses an index built solely from employee-visible chunks. An answer is accepted only when each claim has a nonempty list of known, retrieved citation IDs. The API fills in source metadata and excerpts from SQLite. Claim support is checked separately during evaluation.
- `GET /session` verifies credentials and returns the role. `POST /ask` takes `{"question":"...","as_of":"2026-01-01"}` and returns the applied `as_of` date with either `answered` or `insufficient`. Omit `as_of` to use the server's current date. Dated citations include `effective_from`. Provider or index failures return HTTP 503 with a retry message.

## Evaluate

```sh
uv run --locked pytest -q
uv run --locked python -m kb.evaluate --split heldout --retrieval-only --output var/retrieval.json
uv run --locked python -m kb.evaluate --split heldout --output var/deepseek.json
uv run --locked python -m kb.evaluate --split versions --output var/policy-versions.json
```

For the final command, remove `KB_OFFLINE_DEMO` and configure the DeepSeek key. The JSON report contains the retrieved sections, generated claims, citations, latency and an expected-fact rubric per case. To compare grounding, mark each answered case correct only when all material claims agree with both the rubric and the cited excerpts. Count a substantive answer to a restricted or missing-policy question as an error. `--split dev` runs 11 development cases, including a flight-booking question that tests the manager-approval requirement. The held-out split contains 18 answerable, six missing-policy and six restricted questions.

### Policy-version results

The 12 dated cases include old, current and future editions, a request before the first edition, an employee request for an HR-only threshold, and a question spanning two policies. Both runs use dense retrieval, the same DeepSeek prompt and the same corpus. The comparison changes only whether retrieval filters by effective date.

| Metric | All versions searchable | Effective-date filter |
| --- | ---: | ---: |
| Queries with an inactive edition in the model context | 11/12 | 0/12 |
| Responses citing an inactive edition | 4/12 | 0/12 |
| Answerable cases meeting the rubric by manual review | 0/10 | 10/10 |
| Recall@5 for the labeled edition | 100% | 100% |
| MRR@5 for the labeled edition | 0.600 | 1.000 |

In `v05`, the unfiltered answer listed three hotel limits ($150, $180 and $220). The filtered answer cited the applicable 2026 edition and returned $180. Both runs refused the two unanswerable cases. The dated fixture is small and deliberately places conflicting editions close together in search results. [Per-case report](results/policy-versions.json)

### Held-out retrieval results

These figures and the DeepSeek results below are from the original 16-document benchmark. The held-out commands use December 2, 2026, as the query date so the answer labels stay applicable when future editions come into effect.

| Retrieval | Recall@5 | MRR@5 | Median latency | P95 latency |
| --- | ---: | ---: | ---: | ---: |
| Dense | 100% | 1.000 | 8.50 ms | 13.55 ms |
| Hybrid | 100% | 1.000 | 9.02 ms | 13.35 ms |

Recall counts distinct labeled support sections among the first five chunks. MRR uses the rank of the first labeled section. Latency includes the warm local encoder and retrieval across all 30 questions. Both methods surfaced all labeled evidence on this small synthetic corpus, so dense remains the default.

### DeepSeek answer results

| Retrieval | Answers supported by their citations | Full expected-fact rubric | Correct refusals | Median latency | P95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 18/18 | 17/18 | 12/12 | 1.162 s | 1.546 s |
| Hybrid | 18/18 | 17/18 | 12/12 | 1.110 s | 1.546 s |

Manual review checked all 36 generated answers against the cited excerpts. For `h09`, both modes correctly gave economy class and the booking portal. Both omitted the prior manager-approval requirement included in the rubric. For `h24`, both modes correctly refused to apply the annual-leave carryover rule to sick leave. Each mode refused all six missing-policy and six restricted questions. Latencies are from a single run and include local retrieval and the DeepSeek API call.

### Follow-up on required approvals

The answer prompt now asks for explicit policy conditions that determine whether or when the user can take the recommended action. In a follow-up run of the same 30 held-out questions, both retrieval modes cited the same flight-booking section for `h09` and included prior manager approval. Both met the expected-fact rubric on 18 of 18 answerable questions and correctly refused 12 of 12 requests. Some answers still included supported details beyond the question, such as the documentation checklist in the relocation-threshold answer. The table above records the original benchmark.
