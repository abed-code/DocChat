"""Run pipelines over the dataset and write results/<timestamp>.json + results/latest.md.

uv run python -m docchat_eval.run --pipelines baseline --modes hybrid,vector [--limit 3]
"""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from app.config import Settings
from app.db.session import make_engine, make_session_factory
from app.llm import get_chat_model, get_embeddings
from app.pipelines.registry import build_pipeline
from app.pipelines.schemas import Pipeline, PipelineResult, collect
from app.retrieval.hybrid import HybridRetriever
from langchain_core.callbacks import get_usage_metadata_callback

from docchat_eval.corpus import EVAL_DIR, count_ready, eval_settings, load_config
from docchat_eval.dataset import EvalItem, load_dataset
from docchat_eval.metrics import (
    cost_usd,
    hit_at_k,
    price_for,
    reciprocal_rank,
    refusal_correct,
)
from docchat_eval.report import Record, render_table, summarize

log = logging.getLogger("docchat_eval")
RESULTS_DIR = EVAL_DIR / "results"
SCORE_NAMES = ("faithfulness", "answer_relevancy", "context_precision")

Judge = Callable[[EvalItem, PipelineResult], Awaitable[dict[str, float | None]]]


def make_judge(settings: Settings) -> Judge | None:
    """Ragas LLM-as-judge metrics. None with the fake provider: there's no model to judge with."""
    if settings.llm_provider == "fake":
        return None
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, Faithfulness

    key = settings.openai_api_key
    client = AsyncOpenAI(api_key=key.get_secret_value() if key else None)
    llm = llm_factory(settings.answer_model, client=client)
    faithfulness = Faithfulness(llm=llm)
    relevancy = AnswerRelevancy(
        llm=llm, embeddings=OpenAIEmbeddings(client=client, model=settings.embedding_model)
    )
    precision = ContextPrecision(llm=llm)

    async def judge(item: EvalItem, result: PipelineResult) -> dict[str, float | None]:
        contexts = [c.text for c in result.retrieved]
        q, answer = item.question, result.answer
        outcomes = await asyncio.gather(
            faithfulness.ascore(user_input=q, response=answer, retrieved_contexts=contexts),
            relevancy.ascore(user_input=q, response=answer),
            precision.ascore(
                user_input=q, reference=item.reference_answer or "", retrieved_contexts=contexts
            ),
            return_exceptions=True,  # one flaky judge call shouldn't lose the other scores
        )
        scores: dict[str, float | None] = {}
        for name, outcome in zip(SCORE_NAMES, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                log.warning("%s: %s failed: %r", item.id, name, outcome)
                scores[name] = None
            else:
                scores[name] = float(outcome.value)
        return scores

    return judge


Prices = dict[str, dict[str, float]]


async def run_items(
    pipeline: Pipeline, items: list[EvalItem], prices: Prices, judge: Judge | None
) -> list[Record]:
    records = []
    for n, item in enumerate(items, start=1):
        record: Record = {"id": item.id, "answerable": item.answerable, "error": None}
        record |= dict.fromkeys(
            ("answer", "refused", "refusal_correct", "hit", "rr", "citation_errors",
             "latency_ms", "cost_usd", "usage", "steps", "retrieved", *SCORE_NAMES)
        )  # fmt: skip
        try:
            # Sequential on purpose: concurrent questions would inflate each other's latency.
            # Records every chat-model call inside, per model: the graph uses two models.
            with get_usage_metadata_callback() as usage:
                result = await collect(pipeline(item.question))
        except Exception as e:  # record it and keep going: one bad question shouldn't end a run
            log.exception("%s failed", item.id)
            record["error"] = f"{type(e).__name__}: {e}"
            records.append(record)
            continue

        record |= {
            "answer": result.answer,
            "refused": result.refused,
            "refusal_correct": refusal_correct(item, result),
            "citation_errors": result.citation_errors,
            "latency_ms": result.latency_ms,
            "cost_usd": sum(
                cost_usd(dict(u), price_for(model, prices))
                for model, u in usage.usage_metadata.items()
            ),
            "usage": {model: dict(u) for model, u in usage.usage_metadata.items()},
            "steps": result.steps,  # the graph's path: why it refused, retried or regenerated
            "retrieved": [f"{c.filename}#p{c.page}" for c in result.retrieved],
        }
        if item.answerable and item.source_doc:
            record["hit"] = hit_at_k(result.retrieved, item.source_doc, item.source_pages)
            record["rr"] = reciprocal_rank(result.retrieved, item.source_doc, item.source_pages)
            # Ragas needs an answer and a reference: refusals and unanswerables aren't scored.
            if judge and not result.refused:
                record |= await judge(item, result)
        records.append(record)
        print(f"  [{n}/{len(items)}] {item.id}: refused={result.refused} hit={record['hit']}")
    return records


def git_sha() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


async def main(args: argparse.Namespace) -> None:
    settings = eval_settings()
    papers = load_config()["papers"]
    if await count_ready(settings) != len(papers):
        sys.exit("eval corpus not loaded: run `uv run python -m docchat_eval.corpus fetch` first")
    prices = load_config()["prices"]
    for model in (settings.answer_model, settings.fast_model):  # fail before spending anything
        try:
            price_for(model, prices)
        except KeyError as e:
            sys.exit(str(e))

    items = load_dataset(EVAL_DIR / "dataset.jsonl")[: args.limit]
    engine = make_engine(settings.database_url)
    factory = make_session_factory(engine)
    embeddings = get_embeddings(settings)
    judge = make_judge(settings)
    started = datetime.now(UTC)

    runs, summary = [], []
    for name in args.pipelines.split(","):
        for mode in args.modes.split(","):
            print(f"{name} / {mode}: {len(items)} questions")
            retriever = HybridRetriever(session_factory=factory, embeddings=embeddings, mode=mode)
            pipeline = build_pipeline(
                name,  # type: ignore[arg-type]  # argparse gives str; build_pipeline validates
                retriever=retriever,
                answer_llm=get_chat_model(settings, "answer"),
                fast_llm=get_chat_model(settings, "fast"),
            )
            records = await run_items(pipeline, items, prices, judge)
            runs.append({"pipeline": name, "mode": mode, "records": records})
            summary.append(summarize(name, mode, records))
    await engine.dispose()

    meta: dict[str, Any] = {
        "started_at": started.isoformat(),
        "git_sha": git_sha(),
        "questions": len(items),
        "settings": {
            "llm_provider": settings.llm_provider,
            "answer_model": settings.answer_model,
            "fast_model": settings.fast_model,
            "embedding_model": settings.embedding_model,
            "judge_model": settings.answer_model if judge else None,
            "k": HybridRetriever.model_fields["k"].default,
        },
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{started:%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(meta | {"summary": summary, "runs": runs}, indent=2))

    s = meta["settings"]
    table = render_table(summary)
    (RESULTS_DIR / "latest.md").write_text(
        f"Run {started:%Y-%m-%d %H:%M} UTC · commit `{meta['git_sha']}` · {len(items)} questions"
        f" · answer `{s['answer_model']}` · judge `{s['judge_model']}`"
        f" · provider `{s['llm_provider']}`\n\n{table}\n"
    )
    print(f"\n{table}\n\nwrote {out.relative_to(EVAL_DIR)} and results/latest.md")


def cli() -> None:
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry from our eval runs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipelines", default="baseline", help="comma-separated: baseline,graph")
    parser.add_argument("--modes", default="hybrid,vector", help="comma-separated retrieval modes")
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    asyncio.run(main(parser.parse_args()))


if __name__ == "__main__":
    cli()
