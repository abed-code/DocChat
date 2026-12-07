from uuid import uuid4

import pytest

from app.retrieval.hybrid import rrf_fuse


def test_rrf_rewards_agreement() -> None:
    a, b, c = uuid4(), uuid4(), uuid4()
    fused = rrf_fuse([[a, b], [b, c]])
    assert [cid for cid, _ in fused] == [b, a, c]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)  # b: rank 2 in list 1, rank 1 in list 2
    assert fused[1][1] == pytest.approx(1 / 61)


def test_rrf_single_list_keeps_order() -> None:
    ids = [uuid4() for _ in range(4)]
    assert [cid for cid, _ in rrf_fuse([ids])] == ids


def test_rrf_ties_keep_first_appearance() -> None:
    a, b = uuid4(), uuid4()
    # Both score 1/61; `a` was seen first.
    assert [cid for cid, _ in rrf_fuse([[a], [b]])] == [a, b]


def test_rrf_empty() -> None:
    assert rrf_fuse([[], []]) == []
