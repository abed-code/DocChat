from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Chunk, Document
from app.ingest.service import ingest_document

LONG_TEXT = " ".join(f"word{i}" for i in range(4000))  # several 800-token chunks


class FailOnSecondBatch(DeterministicFakeEmbedding):
    """Succeeds once, then fails: proves nothing from the first batch is kept."""

    calls: int = 0

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("embedding service unavailable")
        return await super().aembed_documents(texts)


async def make_pending(session: AsyncSession, upload_dir: Path, body: str) -> Document:
    doc = Document(filename="notes.txt", mime_type="text/plain")
    session.add(doc)
    await session.commit()
    upload_dir.mkdir(parents=True, exist_ok=True)
    (upload_dir / str(doc.id)).write_text(body, encoding="utf-8")
    return doc


async def chunk_count(session: AsyncSession) -> int:
    return await session.scalar(select(func.count()).select_from(Chunk)) or 0


async def test_ingest_success(
    session: AsyncSession, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    doc = await make_pending(session, tmp_path, LONG_TEXT)
    await ingest_document(doc.id, session_factory, DeterministicFakeEmbedding(size=1536), tmp_path)

    await session.refresh(doc)
    assert doc.status == "ready" and doc.error is None and doc.page_count == 1
    assert await chunk_count(session) >= 5


async def test_embedding_failure_leaves_no_chunks(
    session: AsyncSession, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    doc = await make_pending(session, tmp_path, LONG_TEXT)
    emb = FailOnSecondBatch(size=1536)
    await ingest_document(doc.id, session_factory, emb, tmp_path, batch_size=2)

    await session.refresh(doc)
    assert emb.calls == 2  # the first batch did succeed...
    assert doc.status == "failed" and doc.error == "embedding service unavailable"
    assert await chunk_count(session) == 0  # ...but none of it was saved


async def test_missing_file_marks_failed(
    session: AsyncSession, session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    doc = await make_pending(session, tmp_path, "hi")
    (tmp_path / str(doc.id)).unlink()
    await ingest_document(doc.id, session_factory, DeterministicFakeEmbedding(size=1536), tmp_path)

    await session.refresh(doc)
    assert doc.status == "failed"
