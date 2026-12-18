# ragkit

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

A local-first Retrieval-Augmented Generation (RAG) pipeline with built-in evaluation and monitoring.
Generation runs on [Groq](https://groq.com), while embeddings, reranking and the vector store run on
your machine. No Docker, no paid embedding API, no PyTorch.

## Features

- **Ingestion:** PDF, Markdown and TXT loaders, recursive chunking, idempotent re-runs and per-document versioning.
- **Hybrid retrieval:** BM25 and vector search fused with Reciprocal Rank Fusion, then reranked by a local cross-encoder.
- **Guardrails:** answers "I don't know" when the evidence is weak, and defends against prompt injection in both questions and retrieved text.
- **API:** FastAPI with JSON and streaming (SSE) answers, citations, feedback and health endpoints.
- **Dashboard:** a live web UI with charts, a chat box, alert status and eval results.
- **Evaluation:** Ragas metrics (faithfulness, answer relevancy, context precision and recall), retrieval metrics (hit rate, MRR, recall@k), a pass/fail threshold gate, run comparison and a GitHub Actions workflow.
- **Monitoring:** Arize Phoenix traces, Prometheus metrics, JSON logs, sampled online faithfulness checks and documented alert rules.
- **Rate-limit handling:** retries with exponential backoff and jitter, honoring Groq's `Retry-After`, plus an optional response cache.

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    A["PDF / MD / TXT"] --> B["Clean and chunk"] --> C["Local embeddings"] --> D[("ChromaDB")]
    B --> E[("SQLite registry<br/>versions and hashes")]
  end
  subgraph Query
    Q["Question"] --> G1["Sanitize and<br/>injection check"] --> H["Hybrid retrieval<br/>BM25 + vector, RRF"] --> R["Cross-encoder<br/>rerank"] --> G2{"Enough<br/>context?"}
    G2 -- no --> I["I don't know"]
    G2 -- yes --> L["Groq generation<br/>cited and streamed"]
  end
  D --> H
```

## Quick start

Requires Python 3.11 or newer and a [Groq API key](https://console.groq.com).

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env        # then set GROQ_API_KEY in .env
```

**macOS / Linux**

```bash
python -m venv .venv && source .venv/bin/activate     # or: uv venv
pip install -e ".[dev]"                               # or: uv pip install -e ".[dev]"
cp .env.example .env                                  # then set GROQ_API_KEY in .env
```

Optional extras:

| Extra | Install | Needed for |
|---|---|---|
| `eval` | `pip install -e ".[eval]"` | Full Ragas evaluation |
| `phoenix` | `pip install -e ".[phoenix]"` | Running the Phoenix trace UI in the same environment |

The first run downloads two small ONNX models into `data/models/` (about 130 MB for the embedder and
80 MB for the reranker).

Start the API, index the sample documents and open the dashboard:

```bash
uvicorn ragkit.api:app --port 8000
```

```powershell
# in a second terminal
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ingest -ContentType "application/json" -Body '{}'
```

Then browse to **http://localhost:8000/dashboard**.

## Configuration

All settings come from environment variables or a `.env` file (see `.env.example`).

| Variable | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` | none | Required for queries and evals |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Generation model |
| `GROQ_JUDGE_MODEL` | `openai/gpt-oss-120b` | Model used for evals and online faithfulness checks |
| `GROQ_REASONING_EFFORT` | `low` | `low`, `medium` or `high`. Sent only to `gpt-oss` models |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Local ONNX embeddings via fastembed |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Use `BAAI/bge-reranker-base` for higher quality (about 1 GB) |
| `USE_RERANKER`, `USE_QUERY_REWRITE` | `true`, `false` | Both can be overridden per request |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `800`, `120` | Re-ingest with `--force` after changing |
| `RETRIEVE_K`, `FINAL_K` | `20`, `5` | Candidates retrieved, and chunks sent to the LLM |
| `MIN_RERANK_SCORE`, `MIN_VECTOR_SIM` | `0.05`, `0.40` | Below these the answer is "I don't know" |
| `CACHE_ENABLED`, `CACHE_TTL_S` | `true`, `86400` | Disk cache for temperature-0 calls |
| `ONLINE_EVAL_SAMPLE_RATE` | `0.1` | Share of live answers judged for faithfulness |
| `PHOENIX_ENABLED`, `PHOENIX_ENDPOINT` | `true`, `http://localhost:6006/v1/traces` | Tracing |
| `LOG_LEVEL` | `INFO` | JSON logs on stdout |

> **Model policy:** `llama-3.3-70b-versatile`, `llama-3.1-70b` and any variant of them are rejected at
> startup. Groq retires models regularly, so check the [model list](https://console.groq.com/docs/models)
> and update the two `GROQ_*` variables if a model is removed.

## Usage

### Ingestion

```bash
ragkit ingest                  # index everything in DOCS_DIR, skipping unchanged files
ragkit ingest --force          # re-embed everything (creates a new version of each document)
ragkit ingest --prune          # also remove documents whose files were deleted
ragkit stats                   # show index contents
```

Each file is tracked by content hash. A changed file gets a new version: the new chunks are written
first and the old version is removed afterwards, so the index never has a gap.

### API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ingest` | Index a file or folder inside `DOCS_DIR` |
| `POST` | `/query` | Ask a question. Set `"stream": true` for server-sent events |
| `POST` | `/feedback` | Thumbs up or down for a `request_id` |
| `GET` | `/documents` | Indexed documents and versions |
| `GET` | `/stats` | Aggregated data behind the dashboard |
| `GET` | `/dashboard` | Web dashboard |
| `GET` | `/health` | Index size, models, tracing status |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/docs` | Interactive OpenAPI docs |

Example (`/query` accepts `rewrite`, `use_reranker` and `top_k` per request):

```bash
curl -X POST localhost:8000/query -H 'content-type: application/json' \
     -d '{"question": "How much does the Personal plan cost per year?"}'
```

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/query -ContentType "application/json" `
  -Body '{"question":"How much does the Personal plan cost per year?"}'
```

The response contains the answer, numbered sources with scores, per-stage timings, token usage and a
`request_id` for feedback. Run a single worker, because the metrics registry is per process.

### Dashboard

Open `/dashboard` while the API is running. It shows query volume, answer rate, latency (p50, p95 and per
stage), token usage, cache hit rate, Groq rate-limit hits, sampled faithfulness, user feedback, alert
status, the latest offline eval and indexed documents. It also has a chat box that streams answers with
sources and feedback buttons. If the API is unreachable, the page falls back to demo data.

## Evaluation

```bash
python -m evals.run --name baseline                    # full run: retrieval, Ragas and the gate
python -m evals.run --name quick --retrieval-only      # no LLM calls and no API key, takes seconds
python -m evals.run --name smoke --limit 8 --skip-ragas   # cheap check of generation and guardrails

# compare configurations (each run builds its own isolated index)
python -m evals.run --name no-rerank --no-rerank --no-gate
python -m evals.run --name chunk400 --chunk-size 400 --chunk-overlap 60 --no-gate
python -m evals.compare baseline no-rerank chunk400 --out evals/reports/compare.md

# generate extra test questions from your own documents
python -m evals.generate_synthetic --n 30
```

Reports are written to `evals/reports/<name>/report.json` and `report.md`.

| Group | Metrics |
|---|---|
| Generation (Ragas, Groq judge) | faithfulness, answer relevancy, context precision, context recall |
| Retrieval | hit rate, MRR, recall@k (matched against evidence phrases, so they survive chunk-size changes) |
| Guardrails | abstention accuracy, false-abstain rate |
| Performance | latency p50 and p95, token totals |

`evals/thresholds.yaml` defines the pass/fail gate, and `python -m evals.run` exits with code 1 when a
threshold is missed. `--limit N` takes a mixed sample across documents and unanswerable questions.

The bundled dataset (`evals/dataset.jsonl`) has 30 answerable and 4 unanswerable questions about a
small fictional corpus, so scores on it are easy to max out. Replace the documents and golden set with
your own for meaningful numbers.

**Continuous integration** (`.github/workflows/eval.yml`): lint and unit tests, then a retrieval gate
that needs no secrets, then the full LLM-judged gate (requires a `GROQ_API_KEY` repository secret) with a
reranker-off comparison in the job summary.

> The judge step makes several LLM calls per question. On Groq's free tier expect 429 responses
> (handled automatically with retries) and a runtime of several minutes.

## Monitoring

**Traces.** Each request produces a trace with retrieval, rerank and generation spans, including token
counts. Start Phoenix and open http://localhost:6006:

```bash
pip install -e ".[phoenix]"
phoenix serve
```

**Metrics.** Scrape `/metrics` with Prometheus. A sample config is in `monitoring/prometheus.yml`
(`prometheus --config.file=monitoring/prometheus.yml`). Main series:

- `rag_query_duration_seconds`, `rag_retrieval_duration_seconds`, `rag_rerank_duration_seconds`, `rag_generation_duration_seconds`
- `rag_query_total{outcome="answered|abstained|error"}`
- `rag_tokens_total{type}`, `groq_rate_limit_hits_total`, `rag_cache_requests_total{result}`
- `rag_online_faithfulness_rolling`, `rag_feedback_total{rating}`, `rag_guardrail_total{reason}`

**Online evaluation.** A configurable share of live answers is scored for faithfulness by the judge
model, off the request path. Scores are logged, exported as metrics and stored in SQLite.

**Alert rules** (`monitoring/prometheus_rules.yml`):

| Alert | Condition |
|---|---|
| High latency | p95 query latency above 8 s for 5 minutes |
| Errors | more than 5% of queries failing for 5 minutes |
| Faithfulness drop | rolling sampled faithfulness below 0.70 for 15 minutes |
| Rate limited | more than 10 Groq 429 responses in 5 minutes |
| Abstain spike | more than 40% "I don't know" answers for 30 minutes |
| Thumbs down | more than 30% negative feedback in 1 hour |

Logs are JSON lines on stdout (structlog). User feedback and online eval scores live in the SQLite
database at `SQLITE_PATH`.

## Project structure

```
src/ragkit/
  config.py        settings and the banned-model check
  loaders.py       PDF, Markdown and TXT loading and cleaning
  chunking.py      recursive chunking with versioned chunk ids
  embeddings.py    local ONNX embeddings (fastembed)
  store.py         embedded ChromaDB wrapper
  ingest.py        idempotent, versioned ingestion
  retrieval.py     BM25 + vector fusion and cross-encoder reranking
  llm.py           Groq client: retries, caching, streaming
  guardrails.py    sanitizing, injection defense, context sufficiency
  pipeline.py      the query pipeline
  online_eval.py   sampled faithfulness checks
  tracing.py       OpenTelemetry / Phoenix spans
  metrics.py       Prometheus metrics
  stats.py         dashboard data
  api.py           FastAPI app
  cli.py           ragkit command
  static/          dashboard.html
evals/             dataset, runner, comparison, synthetic generator, thresholds
data/docs/         sample documents
monitoring/        Prometheus config and alert rules
tests/             offline unit tests (no network, no model downloads)
```

## Design notes and limitations

- **Local models, small footprint.** Embeddings and reranking run on ONNX Runtime through fastembed, which avoids a PyTorch install. The default reranker is small; swap it for a larger one when quality matters, and re-check `MIN_RERANK_SCORE` afterwards, since scores differ between rerankers.
- **Weak chunks are still sent to the model.** After reranking, the top `FINAL_K` chunks are passed on even if some score low. This costs tokens and lowers context precision. Filtering by score is a natural next step.
- **Streaming retries only cover opening the stream.** A connection dropped mid-answer is not resumed.
- **BM25 is held in memory** and rebuilt when the index changes, which is fine up to a few hundred thousand chunks.
- **Single process.** Prometheus counters and the dashboard's live numbers reset on restart. Query history and feedback persist in SQLite.
- **Scaling later:** a Chroma server or Qdrant/pgvector, OpenSearch for BM25, a GPU reranker, queued ingestion, Redis instead of the disk cache, Postgres instead of SQLite, and Prometheus multiprocess mode.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) for the setup, the checks to
run and the project's ground rules before opening a pull request.

## License

Released under the [MIT License](LICENSE).
