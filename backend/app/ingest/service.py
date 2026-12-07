import asyncio
import logging
import uuid
from pathlib import Path

from langchain_core.embeddings import Embeddings
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Chunk, Document
from app.ingest.chunk import chunk_pages
from app.ingest.parse import parse_file

log = logging.getLogger(__name__)


async def ingest_document(
    document_id: uuid.UUID,
    session_factory: async_sessionmaker[AsyncSession],
    embeddings: Embeddings,
    upload_dir: Path,
    batch_size: int = 100,
) -> None:
    """parse -> chunk -> embed -> store. All chunks + `ready` commit together, or nothing does."""
    async with session_factory() as session:
        doc = await session.get(Document, document_id)
        if doc is None:  # deleted before we got to it
            return
        try:
            path = upload_dir / str(document_id)
            # Parsing/chunking is CPU work: run it in a thread so the event loop stays free.
            pages = await asyncio.to_thread(parse_file, path, doc.mime_type)
            drafts = await asyncio.to_thread(chunk_pages, pages)

            vectors: list[list[float]] = []
            for i in range(0, len(drafts), batch_size):
                batch = [d.text for d in drafts[i : i + batch_size]]
                vectors.extend(await embeddings.aembed_documents(batch))

            session.add_all(
                Chunk(
                    document_id=document_id,
                    ordinal=d.ordinal,
                    page=d.page,
                    char_start=d.char_start,
                    char_end=d.char_end,
                    text=d.text,
                    embedding=v,
                )
                for d, v in zip(drafts, vectors, strict=True)
            )
            doc.status, doc.page_count = "ready", len(pages)
            await session.commit()
        except Exception as e:
            log.exception("ingestion failed for document %s", document_id)
            await session.rollback()  # discards any chunks added above
            doc = await session.get(Document, document_id)
            if doc is not None:
                doc.status, doc.error = "failed", str(e)[:500]
                await session.commit()
