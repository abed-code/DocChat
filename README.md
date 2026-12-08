# DocChat

[![CI](https://github.com/abed-code/DocChat/actions/workflows/ci.yml/badge.svg)](https://github.com/abed-code/DocChat/actions/workflows/ci.yml)

**Ask questions about your documents and get answers with clickable citations to the exact source passage.**

DocChat is a retrieval-augmented generation (RAG) app built as an AI-engineering portfolio project. The focus is not just "chat with your PDFs" — it's **measuring** whether a smarter retrieval pipeline actually beats a simple one.

> 🚧 **Work in progress.** See [Roadmap](#roadmap) for what's built so far.

## What it does

1. **Upload** PDF, Markdown or text files. They're split into page-aware chunks, embedded, and stored in Postgres.
2. **Ask** a question. DocChat finds the most relevant passages with **hybrid search** (keyword + vector) and streams an answer.
3. **Verify.** Every claim cites its source as `[1]`, `[2]`… Click a citation to open the document at that page with the passage highlighted.
4. **Say "I don't know".** When the documents don't contain the answer, DocChat says so instead of making one up.

## Two pipelines, one eval

DocChat ships two interchangeable answer pipelines and an evaluation harness that compares them.

| | Pipeline | How it works |
|---|---|---|
| **A** | Baseline chain | search → answer |
| **B** | Corrective RAG ([LangGraph](https://github.com/langchain-ai/langgraph)) | search → grade relevance → answer, or rewrite the query and search again / refuse → check the answer is grounded in the sources |

```
retrieve → grade_chunks ─┬─ ≥2 relevant ──────────► generate → check_grounding ─┬─ grounded ──► done
   ▲                     ├─ too few, 1st search ──► rewrite_query ─┐            └─ not grounded ──► regenerate once, then refuse
   └─────────────────────┼─────────────────────────────────────────┘
                         └─ too few again / nothing to search ─► refuse ("I don't know")
```

It searches with the question as asked first and only rewrites the query when that search comes back thin. That saves an LLM call on most questions, and with no documents at all it refuses without calling a model.

The eval runs both pipelines (and vector-only vs hybrid search) over a fixed corpus and 40 hand-written questions, including questions the documents **can't** answer, and reports:

- **Retrieval:** hit@k, MRR — did search find the right page?
- **Answers:** faithfulness, answer relevancy, context precision ([Ragas](https://github.com/explodinggradients/ragas))
- **Honesty:** refusal accuracy on unanswerable questions, invalid citations per answer
- **Cost & speed:** p50/p95 latency, $ per query

### Eval corpus and dataset

The corpus is 7 papers about RAG itself, all **CC BY 4.0 or CC0** (licenses checked on arXiv), pinned to an exact arXiv version and SHA-256 checksum so every run indexes the same bytes ([`eval/corpus.toml`](eval/corpus.toml)):

| Paper | License |
|---|---|
| [Seven Failure Points When Engineering a RAG System](https://arxiv.org/abs/2401.05856v1) | CC BY 4.0 |
| [Self-RAG](https://arxiv.org/abs/2310.11511v1) | CC BY 4.0 |
| [Ragas](https://arxiv.org/abs/2309.15217v2) | CC BY 4.0 |
| [Adaptive-RAG](https://arxiv.org/abs/2403.14403v2) | CC0 1.0 |
| [REPLUG](https://arxiv.org/abs/2301.12652v4) | CC BY 4.0 |
| [Searching for Best Practices in RAG](https://arxiv.org/abs/2407.01219v1) | CC BY 4.0 |
| [Chain-of-Note](https://arxiv.org/abs/2311.09210v2) | CC BY 4.0 |

The dataset ([`eval/dataset.jsonl`](eval/dataset.jsonl)) has **40 questions**:

- **32 answerable**, each with a reference answer and its source document and page(s). A script checked that every answer's key fact appears on the listed page.
- **8 unanswerable**: 2 off-topic, and 6 **traps** that sound close to the papers but aren't answered by them (e.g. *"What learning rate was used to fine-tune GPT-4 for Chain-of-Note?"*: the paper lists learning rates, but for LLaMa-2, not GPT-4). These test the "Missing Content" failure point from the Seven Failure Points paper: a good system says "I don't know".

**Results:** _coming soon: baseline numbers first, then the LangGraph comparison._

## Tech stack

| Layer | Choice |
|---|---|
| Backend | Python 3.12, [uv](https://docs.astral.sh/uv/), FastAPI, pydantic-settings |
| LLM | LangChain, LangGraph, OpenAI (`text-embedding-3-small` + GPT models) |
| Database | Postgres 16 + [pgvector](https://github.com/pgvector/pgvector) (HNSW) + built-in full-text search, SQLAlchemy 2 async, Alembic |
| Search | Hybrid: vector + keyword, fused with Reciprocal Rank Fusion |
| Frontend | Next.js (TypeScript), Tailwind, react-pdf |
| Eval | Ragas + custom retrieval/refusal metrics, optional LangSmith tracing |
| Testing | pytest, testcontainers (real Postgres), Vitest, Playwright |
| Ops | Docker Compose, GitHub Actions |

## Architecture

```
web (Next.js) ──SSE / REST──► api (FastAPI)
                                ├─ ingest:    parse → chunk → embed → store
                                ├─ retrieve:  vector + keyword search → RRF
                                ├─ pipelines: baseline (LangChain) | corrective RAG (LangGraph)
                                └─ Postgres + pgvector
eval/ (CLI) ──runs pipelines in-process──► same retriever + DB
```

## Project layout

```
backend/    FastAPI app (app/) and tests (tests/)
eval/       corpus manifest and dataset (harness in progress)
frontend/   Next.js app                     (planned)
```

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/), Docker.

```bash
cp .env.example .env                  # add your OPENAI_API_KEY
docker compose up db -d               # Postgres 16 + pgvector on :5432
cd backend
uv sync                               # install dependencies
uv run alembic upgrade head           # create tables and indexes
uv run uvicorn --factory app.main:create_app --reload  # http://localhost:8000/docs
```

### Tests

```bash
cd backend
uv run pytest        # needs Docker running; no API key needed
```

Tests run against a **real** Postgres + pgvector started by [testcontainers](https://testcontainers.com/), not mocks. They never call OpenAI: `LLM_PROVIDER=fake` swaps in deterministic fake models. A test also fails if a model changes without a matching Alembic migration.

## Roadmap

- [x] Backend skeleton, typed config, health check
- [x] Postgres + pgvector schema, migrations, CI
- [x] Ingestion (parse, chunk, embed) and hybrid search
- [x] Baseline pipeline + streaming chat API
- [ ] Eval harness + baseline results — corpus and dataset done, harness in progress
- [ ] LangGraph corrective RAG pipeline + comparison results
- [ ] Frontend: document library, chat, citation viewer
- [ ] Docker Compose stack, end-to-end test, demo
