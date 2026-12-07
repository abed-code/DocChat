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
| **B** | Corrective RAG ([LangGraph](https://github.com/langchain-ai/langgraph)) | rewrite query → search → grade relevance → answer, or retry with a new query / refuse → check the answer is grounded in the sources |

```
rewrite_query → retrieve → grade_chunks ─┬─ enough relevant ──► generate → check_grounding ─┬─ grounded ──► done
                                          ├─ too few, retry ───► rewrite_query               └─ not grounded ──► regenerate once, then refuse
                                          └─ too few, gave up ─► refuse ("I don't know")
```

The eval runs both pipelines (and vector-only vs hybrid search) over a fixed set of documents and ~40 hand-written questions, including questions the documents **can't** answer, and reports:

- **Retrieval:** hit@k, MRR — did search find the right page?
- **Answers:** faithfulness, answer relevancy, context precision ([Ragas](https://github.com/explodinggradients/ragas))
- **Honesty:** refusal accuracy on unanswerable questions, invalid citations per answer
- **Cost & speed:** p50/p95 latency, $ per query

**Results:** _coming in milestone 5._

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
frontend/   Next.js app                     (planned)
eval/       eval harness, dataset, results  (planned)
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
- [ ] Baseline pipeline + streaming chat API
- [ ] Eval harness + baseline results
- [ ] LangGraph corrective RAG pipeline + comparison results
- [ ] Frontend: document library, chat, citation viewer
- [ ] Docker Compose stack, end-to-end test, demo
