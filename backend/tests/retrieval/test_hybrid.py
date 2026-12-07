from dataclasses import dataclass
from uuid import UUID

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import EMBEDDING_DIM, Chunk, Document
from app.retrieval.hybrid import HybridRetriever, hybrid_search, to_retrieved


def axis(i: int) -> list[float]:
    """A unit vector along dimension i: chunks on different axes are unrelated to each other."""
    v = [0.0] * EMBEDDING_DIM
    v[i] = 1.0
    return v


@dataclass
class Seeded:
    pgvector: UUID  # contains the rare word "pgvector"; embedding on axis 0
    cats: UUID  # about cats; embedding on axis 1
    pasta: UUID  # about pasta; embedding on axis 2


async def add_doc(
    session: AsyncSession, filename: str, chunks: list[tuple[str, list[float]]], status: str
) -> list[UUID]:
    doc = Document(filename=filename, mime_type="text/plain", status=status)
    session.add(doc)
    await session.flush()
    rows = [
        Chunk(
            document_id=doc.id,
            ordinal=i,
            page=i + 1,
            char_start=0,
            char_end=len(body),
            text=body,
            embedding=emb,
        )
        for i, (body, emb) in enumerate(chunks)
    ]
    session.add_all(rows)
    await session.commit()
    return [r.id for r in rows]


@pytest.fixture
async def seeded(session: AsyncSession) -> Seeded:
    ids = await add_doc(
        session,
        "notes.txt",
        [
            ("pgvector stores embeddings inside Postgres", axis(0)),
            ("the cat sat on the mat", axis(1)),
            ("cooking pasta in salted water", axis(2)),
        ],
        status="ready",
    )
    return Seeded(*ids)


async def test_keyword_mode_finds_exact_term(session: AsyncSession, seeded: Seeded) -> None:
    res = await hybrid_search(session, "pgvector", axis(1), mode="keyword")
    assert [r.chunk_id for r in res] == [seeded.pgvector]  # only exact-word matches


async def test_keyword_mode_uses_stemming(session: AsyncSession, seeded: Seeded) -> None:
    res = await hybrid_search(session, "cooked", axis(5), mode="keyword")
    assert [r.chunk_id for r in res] == [seeded.pasta]  # "cooked" ~ "cooking"


async def test_vector_mode_ranks_by_meaning(session: AsyncSession, seeded: Seeded) -> None:
    res = await hybrid_search(session, "kittens", axis(1), mode="vector")
    assert res[0].chunk_id == seeded.cats  # no shared words, closest vector


async def test_hybrid_combines_both_signals(session: AsyncSession, seeded: Seeded) -> None:
    # Keyword search can only find the pgvector chunk; vector search puts cats first.
    res = await hybrid_search(session, "pgvector", axis(1), mode="hybrid", k=2)
    ids = [r.chunk_id for r in res]
    # pgvector is in BOTH lists (keyword #1, vector lower), so RRF ranks it first;
    # cats is vector #1 only. Neither single method returns exactly this pair.
    assert ids == [seeded.pgvector, seeded.cats]
    assert res[0].score > res[1].score


async def test_result_carries_citation_fields(session: AsyncSession, seeded: Seeded) -> None:
    (top,) = await hybrid_search(session, "pasta", axis(2), k=1)
    assert top.filename == "notes.txt"
    assert top.page == 3
    assert top.text == "cooking pasta in salted water"
    assert (top.char_start, top.char_end) == (0, len(top.text))


async def test_returns_at_most_k(session: AsyncSession, seeded: Seeded) -> None:
    assert len(await hybrid_search(session, "anything", axis(0), k=2)) == 2


async def test_excludes_non_ready_documents(session: AsyncSession) -> None:
    await add_doc(session, "p.txt", [("pgvector draft", axis(0))], status="pending")
    await add_doc(session, "f.txt", [("pgvector broken", axis(0))], status="failed")
    assert await hybrid_search(session, "pgvector", axis(0)) == []


async def test_no_documents_returns_empty(session: AsyncSession) -> None:
    assert await hybrid_search(session, "anything", axis(0)) == []


async def test_punctuation_heavy_query_is_safe(session: AsyncSession, seeded: Seeded) -> None:
    # websearch_to_tsquery never raises on user input, unlike to_tsquery.
    res = await hybrid_search(session, 'what\'s "pgvector" -cats OR (?', axis(0))
    assert res[0].chunk_id == seeded.pgvector


class AxisEmbeddings(Embeddings):
    """Maps known words to axes so the retriever's query embedding is predictable."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return axis(1) if "cat" in text else axis(2)


async def test_retriever_returns_langchain_documents(
    session_factory: async_sessionmaker[AsyncSession], seeded: Seeded
) -> None:
    retriever = HybridRetriever(session_factory=session_factory, embeddings=AxisEmbeddings(), k=1)
    docs = await retriever.ainvoke("cat")
    assert docs[0].page_content == "the cat sat on the mat"
    assert to_retrieved(docs)[0].chunk_id == seeded.cats
