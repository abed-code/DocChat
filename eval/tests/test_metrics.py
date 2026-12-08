import pytest
from conftest import item, rc, result

from docchat_eval.metrics import cost_usd, hit_at_k, percentile, reciprocal_rank, refusal_correct


def test_hit_and_rr():
    chunks = [rc(filename="b.pdf", page=1), rc(filename="a.pdf", page=3)]
    assert hit_at_k(chunks, "a.pdf", [3]) and reciprocal_rank(chunks, "a.pdf", [3]) == 0.5
    assert not hit_at_k(chunks, "z.pdf", [1]) and reciprocal_rank(chunks, "z.pdf", [1]) == 0.0


def test_any_listed_page_counts():
    # An answer spanning pages 2-3: a chunk from either page is a hit.
    assert reciprocal_rank([rc(page=2)], "a.pdf", [2, 3]) == 1.0
    assert not hit_at_k([rc(page=4)], "a.pdf", [2, 3])


def test_refusal_correct():
    assert refusal_correct(item(answerable=False), result(refused=True))
    assert not refusal_correct(item(answerable=False), result(refused=False))
    assert refusal_correct(item(answerable=True), result(refused=False))
    assert not refusal_correct(item(answerable=True), result(refused=True))


def test_percentile_interpolates():
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([10, 20, 30, 40], 100) == 40
    assert percentile([7], 95) == 7
    with pytest.raises(ValueError):
        percentile([], 50)


def test_cost_usd():
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    assert cost_usd(usage, {"input": 0.15, "output": 0.6}) == 0.15
    usage = {"input_tokens": 2000, "output_tokens": 500}
    assert cost_usd(usage, {"input": 0.4, "output": 1.6}) == pytest.approx(0.0016)
