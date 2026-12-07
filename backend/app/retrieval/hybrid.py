from dataclasses import asdict, dataclass
from typing import Literal
from uuid import UUID

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Chunk, Document

SearchMode = Literal["hybrid", "vector", "keyword"]
RRF_K = 60


@dataclass(frozen=True)
class RetrievedChunk:
    """Everything a pipeline needs to quote a chunk and cite it."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    page: int
    char_start: int
    char_end: int
    text: str
    score: float  # RRF score: higher is better


def rrf_fuse(rankings: list[list[UUID]], k: int = RRF_K) -> list[tuple[UUID, float]]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over every list an id appears in.

    Uses positions only, so lists with incomparable scores (cosine distance vs ts_rank)
    can be merged without normalising them.
    """
    scores: dict[UUID, float] = {}  # dicts keep insertion order: ties stay first-seen first
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)  # stable sort


def _ready_chunk_ids() -> Select[UUID]:
    # Only search documents that finished ingesting.
    return (
        select(Chunk.id)
        .join(Document, Document.id == Chunk.document_id)
        .where(Document.status == "ready")
    )


async def hybrid_search(
    session: AsyncSession,
    query: str,
    query_embedding: list[float],
    k: int = 6,
    mode: SearchMode = "hybrid",
    per_method: int = 20,
) -> list[RetrievedChunk]:
    rankings: list[list[UUID]] = []

    if mode in ("hybrid", "vector"):
        # `<=>` is cosine distance (smaller = closer); served by the HNSW index at scale.
        # shortcut: HNSW filters after the index scan, so a mostly-unready corpus may return
        # fewer than per_method rows; enable `hnsw.iterative_scan` if that ever matters.
        vector_q = (
            _ready_chunk_ids()
            .order_by(Chunk.embedding.cosine_distance(query_embedding), Chunk.id)
            .limit(per_method)
        )
        rankings.append(list(await session.scalars(vector_q)))

    if mode in ("hybrid", "keyword"):
        # websearch_to_tsquery accepts any user text (quotes, OR, -word) without syntax errors.
        tsquery = func.websearch_to_tsquery("english", query)
        keyword_q = (
            _ready_chunk_ids()
            .where(Chunk.tsv.op("@@")(tsquery))
            .order_by(func.ts_rank(Chunk.tsv, tsquery).desc(), Chunk.id)
            .limit(per_method)
        )
        rankings.append(list(await session.scalars(keyword_q)))

    top = rrf_fuse(rankings)[:k]
    if not top:
        return []

    rows = await session.execute(
        select(Chunk, Document.filename)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.id.in_([chunk_id for chunk_id, _ in top]))
    )
    by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}

    results = []
    for chunk_id, score in top:  # keep the fused order; SQL `IN` doesn't preserve it
        chunk, filename = by_id[chunk_id]
        results.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page=chunk.page,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                text=chunk.text,
                score=score,
            )
        )
    return results


class HybridRetriever(BaseRetriever):
    """LangChain wrapper so pipelines just call `await retriever.ainvoke(question)`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_factory: async_sessionmaker[AsyncSession]
    embeddings: Embeddings
    k: int = 6
    mode: SearchMode = "hybrid"

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[LCDocument]:
        raise NotImplementedError("HybridRetriever is async-only: use `ainvoke`")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[LCDocument]:
        embedding = await self.embeddings.aembed_query(query)
        async with self.session_factory() as session:
            chunks = await hybrid_search(session, query, embedding, k=self.k, mode=self.mode)
        return [LCDocument(page_content=c.text, metadata=asdict(c)) for c in chunks]


def to_retrieved(docs: list[LCDocument]) -> list[RetrievedChunk]:
    return [RetrievedChunk(**d.metadata) for d in docs]
