"""Pure scoring functions: no I/O, no models, so they're cheap to test exactly."""

from app.pipelines.schemas import PipelineResult
from app.retrieval.hybrid import RetrievedChunk

from docchat_eval.dataset import EvalItem


def _first_hit(retrieved: list[RetrievedChunk], doc: str, pages: list[int]) -> int | None:
    """1-based rank of the first chunk from `doc` on one of `pages`, or None."""
    for rank, chunk in enumerate(retrieved, start=1):
        if chunk.filename == doc and chunk.page in pages:
            return rank
    return None


def hit_at_k(retrieved: list[RetrievedChunk], doc: str, pages: list[int]) -> bool:
    """Did the right page come back at all? (k = however many the retriever returned)"""
    return _first_hit(retrieved, doc, pages) is not None


def reciprocal_rank(retrieved: list[RetrievedChunk], doc: str, pages: list[int]) -> float:
    """1/rank of the first right chunk: 1.0 if it came first, 0.5 second, 0 if missing."""
    rank = _first_hit(retrieved, doc, pages)
    return 1 / rank if rank else 0.0


def refusal_correct(item: EvalItem, result: PipelineResult) -> bool:
    """Right call either way: refused an unanswerable question, or answered an answerable one."""
    return result.refused != item.answerable


def percentile(values: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (same as numpy's default)."""
    if not values:
        raise ValueError("percentile of no values")
    s = sorted(values)
    pos = (len(s) - 1) * p / 100
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def price_for(model: str, prices: dict[str, dict[str, float]]) -> dict[str, float]:
    """OpenAI reports dated names (gpt-4.1-mini-2025-04-14): use the longest matching prefix."""
    matches = [name for name in prices if model.startswith(name)]
    if not matches:
        raise KeyError(f"no price for model {model!r} in corpus.toml [prices]")
    return prices[max(matches, key=len)]


def cost_usd(usage: dict[str, int], price: dict[str, float]) -> float:
    """`price` is USD per 1M tokens: {"input": ..., "output": ...}."""
    return (
        usage["input_tokens"] * price["input"] + usage["output_tokens"] * price["output"]
    ) / 1_000_000
