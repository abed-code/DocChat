"""Turn per-question records into one summary row per pipeline x mode, and a markdown table."""

from statistics import mean
from typing import Any

from docchat_eval.metrics import percentile

Record = dict[str, Any]  # one question's outcome, as written to results/<timestamp>.json

COLUMNS = [
    "pipeline", "mode", "n", "errors", "hit@6", "MRR", "faithfulness", "answer relevancy",
    "context precision", "refusal acc.", "citation errors/answer", "p50 ms", "p95 ms", "$/query",
]  # fmt: skip


def _mean(values: list[Any]) -> float | None:
    present = [v for v in values if v is not None]
    return float(mean(present)) if present else None  # mean of all-True bools is int 1


def summarize(pipeline: str, mode: str, records: list[Record]) -> dict[str, Any]:
    ok = [r for r in records if r["error"] is None]  # errored questions are counted, not scored
    answerable = [r for r in ok if r["answerable"]]
    answered = [r for r in ok if not r["refused"]]
    latencies = [r["latency_ms"] for r in ok]
    return {
        "pipeline": pipeline,
        "mode": mode,
        "n": len(records),
        "errors": len(records) - len(ok),
        "hit@6": _mean([r["hit"] for r in answerable]),
        "MRR": _mean([r["rr"] for r in answerable]),
        "faithfulness": _mean([r["faithfulness"] for r in ok]),
        "answer relevancy": _mean([r["answer_relevancy"] for r in ok]),
        "context precision": _mean([r["context_precision"] for r in ok]),
        "refusal acc.": _mean([r["refusal_correct"] for r in ok]),
        "citation errors/answer": _mean([r["citation_errors"] for r in answered]),
        "p50 ms": percentile(latencies, 50) if latencies else None,
        "p95 ms": percentile(latencies, 95) if latencies else None,
        "$/query": _mean([r["cost_usd"] for r in ok]),
    }


def _fmt(value: Any, column: str) -> str:
    if value is None:
        return "–"
    if column == "$/query":
        return f"{value:.5f}"
    if column in ("p50 ms", "p95 ms"):
        return f"{value:.0f}"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def render_table(summary: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
        *("| " + " | ".join(_fmt(row[c], c) for c in COLUMNS) + " |" for row in summary),
    ]
    return "\n".join(lines)
