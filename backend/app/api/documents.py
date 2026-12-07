import uuid
from datetime import datetime
from pathlib import Path, PurePath
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document
from app.db.session import get_session
from app.ingest.service import ingest_document

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# The extension decides the type; the browser-declared content type is client input.
MIME_BY_EXTENSION = {".pdf": "application/pdf", ".md": "text/markdown", ".txt": "text/plain"}
CHUNK_BYTES = 1024 * 1024

Session = Annotated[AsyncSession, Depends(get_session)]


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    mime_type: str
    status: str
    error: str | None
    page_count: int | None
    created_at: datetime


def upload_dir(request: Request) -> Path:
    path: Path = request.app.state.settings.upload_dir
    return path


async def get_or_404(session: AsyncSession, document_id: uuid.UUID) -> Document:
    doc = await session.get(Document, document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    return doc


async def save_upload(file: UploadFile, dest: Path) -> None:
    """Stream to disk in 1 MB pieces, enforcing the size limit without loading it all."""
    size = 0
    with dest.open("wb") as out:
        while piece := await file.read(CHUNK_BYTES):
            size += len(piece)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "file is larger than 25 MB")
            out.write(piece)
    if size == 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "file is empty")


@router.post("", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile, request: Request, session: Session, background: BackgroundTasks
) -> DocumentOut:
    # Keep only the final name component: "../../evil.txt" -> "evil.txt" (display only).
    filename = PurePath((file.filename or "").replace("\\", "/")).name[:255]
    mime_type = MIME_BY_EXTENSION.get(PurePath(filename).suffix.lower())
    if mime_type is None:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "only .pdf, .md, .txt")

    document_id = uuid.uuid4()
    folder = upload_dir(request)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / str(document_id)  # never the client's filename
    try:
        await save_upload(file, dest)
        if mime_type == "application/pdf":
            with dest.open("rb") as f:
                if f.read(5) != b"%PDF-":  # every PDF starts with this signature
                    raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "not a valid PDF")
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise

    doc = Document(id=document_id, filename=filename, mime_type=mime_type)
    session.add(doc)
    await session.commit()

    background.add_task(
        ingest_document,
        document_id,
        request.app.state.session_factory,
        request.app.state.embeddings,
        folder,
    )
    return DocumentOut.model_validate(doc)


@router.get("")
async def list_documents(session: Session) -> list[DocumentOut]:
    docs = await session.scalars(select(Document).order_by(Document.created_at.desc()))
    return [DocumentOut.model_validate(d) for d in docs]


@router.get("/{document_id}")
async def get_document(document_id: uuid.UUID, session: Session) -> DocumentOut:
    return DocumentOut.model_validate(await get_or_404(session, document_id))


@router.get("/{document_id}/file")
async def get_document_file(
    document_id: uuid.UUID, request: Request, session: Session
) -> FileResponse:
    doc = await get_or_404(session, document_id)
    return FileResponse(
        upload_dir(request) / str(doc.id),
        media_type=doc.mime_type,
        filename=doc.filename,
        content_disposition_type="inline",  # show in the browser's viewer, don't download
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: uuid.UUID, request: Request, session: Session) -> Response:
    doc = await get_or_404(session, document_id)
    await session.delete(doc)  # chunks go with it (ON DELETE CASCADE)
    await session.commit()
    (upload_dir(request) / str(document_id)).unlink(missing_ok=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
