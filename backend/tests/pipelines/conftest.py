from dataclasses import asdict
from uuid import uuid4

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document as LCDocument
from langchain_core.retrievers import BaseRetriever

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


class StaticRetriever(BaseRetriever):
    """Returns the same chunks for any question: pipeline tests without a database."""

    chunks: list[RetrievedChunk]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[LCDocument]:
        return [LCDocument(page_content=c.text, metadata=asdict(c)) for c in self.chunks]
