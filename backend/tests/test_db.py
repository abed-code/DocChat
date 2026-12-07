import uuid

import pytest
from alembic import command
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Document
from tests.conftest import alembic_config


def make_chunk(document_id: uuid.UUID, ordinal: int, body: str) -> Chunk:
    return Chunk(
        document_id=document_id,
        ordinal=ordinal,
        page=1,
        char_start=0,
        char_end=len(body),
        text=body,
        embedding=[0.1] * 1536,
    )


async def add_document(session: AsyncSession, *bodies: str) -> Document:
    doc = Document(filename="a.pdf", mime_type="application/pdf")
    session.add(doc)
    await session.flush()  # assigns doc.id without committing
    session.add_all(make_chunk(doc.id, i, b) for i, b in enumerate(bodies))
    await session.commit()
    return doc


async def test_migration_creates_extension_and_indexes(session: AsyncSession) -> None:
    ext = await session.scalar(text("select extname from pg_extension where extname = 'vector'"))
    assert ext == "vector"
    indexes = set(
        await session.scalars(text("select indexname from pg_indexes where tablename = 'chunks'"))
    )
    assert {"ix_chunks_embedding_hnsw", "ix_chunks_tsv_gin", "ix_chunks_document_id"} <= indexes


async def test_new_document_defaults_to_pending(session: AsyncSession) -> None:
    doc = await add_document(session)
    assert doc.status == "pending"
    assert doc.created_at is not None


async def test_delete_document_cascades_chunks(session: AsyncSession) -> None:
    doc = await add_document(session, "one", "two")
    await session.execute(delete(Document).where(Document.id == doc.id))
    await session.commit()
    assert await session.scalar(select(func.count()).select_from(Chunk)) == 0


async def test_tsv_is_generated_from_text(session: AsyncSession) -> None:
    await add_document(session, "Transformers use attention mechanisms")
    match = await session.scalar(
        text("select tsv @@ to_tsquery('english', 'mechanism') from chunks")
    )
    assert match is True  # stemming: "mechanisms" matches "mechanism"


async def test_invalid_status_rejected(session: AsyncSession) -> None:
    session.add(Document(filename="a.pdf", mime_type="application/pdf", status="done"))
    with pytest.raises(IntegrityError):
        await session.commit()


async def test_embedding_round_trips(session: AsyncSession) -> None:
    await add_document(session, "hello")
    emb = await session.scalar(select(Chunk.embedding))
    assert len(emb) == 1536 and float(emb[0]) == pytest.approx(0.1)


def test_models_match_migrations(pg_url: str) -> None:
    # Fails if a model changed without a matching migration (same as `alembic check`).
    command.check(alembic_config(pg_url))
