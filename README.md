# Meridian People · Enterprise Knowledge Base

Meridian People answers questions about a fictional company's HR policies and onboarding. Each answer cites the policy section and shows the verbatim excerpt. The same relocation question produces different results for an employee and an HR reviewer because the server filters the searchable corpus before ranking.

[Watch the 2:48 walkthrough](demo/walkthrough.mp4) · [Retrieval benchmark](results/heldout-retrieval.json) · [DeepSeek answer benchmark](results/heldout-deepseek.json)

## Run locally

Use Python 3.13 and [uv](https://docs.astral.sh/uv/getting-started/installation/). The first import downloads the FastEmbed ONNX model. The documents and embeddings stay local during indexing. In live mode DeepSeek receives the current question and up to five excerpts the current account can read.

```sh
uv sync --locked
uv run --locked python -m kb.ingest
```

Copy `.env.example` to `.env` and set `DEEPSEEK_API_KEY` to use `deepseek-flash`. For the guided walkthrough, set `KB_OFFLINE_DEMO=1` in `.env`. The walkthrough uses the real BGE and SQLite retrieval pipeline with scripted extractive answers for the questions below. It runs without a DeepSeek account.

Start the API and UI in two terminals in the repository root.

```sh
uv run --locked uvicorn kb.api:app_factory --factory --host 127.0.0.1 --port 8000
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

## How it works

```mermaid
flowchart LR
    MD[Markdown policies] --> Import[Section chunking and BGE embeddings]
    Import --> DB[(SQLite chunks and role-specific FTS5)]
    UI[Streamlit] --> API[FastAPI authenticates demo account]
    API --> Search[Search authorized chunks]
    DB --> Search
    Search --> Draft[DeepSeek JSON answer]
    Draft --> Verify[Validate citation IDs and attach excerpts]
    Verify --> UI
```

- The index holds **16 documents and 48 chunks**. The import builds a complete snapshot, reuses embeddings for unchanged text and publishes the vector and FTS changes in one transaction. Removing a Markdown file removes its entries on reimport. New files follow the `id`, `title` and `audience` metadata convention in `data/docs`.
- Dense search uses exact cosine ranking with `BAAI/bge-small-en-v1.5`. Hybrid search fuses the top 20 results from each of cosine search and SQLite BM25 with reciprocal rank fusion (`k=60`). The API sends up to five chunks to the answer model. `KB_RETRIEVAL=hybrid` enables that mode for the UI.
- The API derives the role from the local demo credentials. Employee lexical search uses an index built solely from employee-visible chunks. An answer is accepted only when each claim has a nonempty list of known, retrieved citation IDs. The API fills in source metadata and excerpts from SQLite. Claim support is checked separately during evaluation.
- `GET /session` verifies credentials and returns the role. `POST /ask` takes `{"question":"..."}` and returns `answered` with claims and citations, or `insufficient` with a common message. Provider or index failures return HTTP 503 with a retry message. This demo uses loopback services and fictional data.

## Evaluate

```sh
uv run --locked pytest -q
uv run --locked python -m kb.evaluate --split heldout --retrieval-only --output var/retrieval.json
uv run --locked python -m kb.evaluate --split heldout --output var/deepseek.json
```

For the final command, remove `KB_OFFLINE_DEMO` and configure the DeepSeek key. The JSON report contains the retrieved sections, generated claims, citations, latency and an expected-fact rubric per case. To compare grounding, mark each answered case correct only when all material claims agree with both the rubric and the cited excerpts. Count a substantive answer to a restricted or missing-policy question as an error. `--split dev` runs the 10 development cases. The held-out split contains 18 answerable, six missing-policy and six restricted questions.

### Held-out retrieval results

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
