from uuid import uuid4

import pytest

from app.retrieval.hybrid import RetrievedChunk


def make_chunk(n: int, text: str | None = None) -> RetrievedChunk:
    body = text or f"Source number {n} text. " * 20
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename=f"doc{n}.pdf",
        page=n,
        char_start=0,
        char_end=len(body),
        text=body,
        score=1 / (60 + n),
    )


@pytest.fixture
def chunks3() -> list[RetrievedChunk]:
    return [make_chunk(n) for n in (1, 2, 3)]
