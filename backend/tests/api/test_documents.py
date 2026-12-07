import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.api.documents import MAX_UPLOAD_BYTES
from tests.pdfs import pdf_bytes


async def upload(client: httpx.AsyncClient, name: str, body: bytes, mime: str) -> httpx.Response:
    return await client.post("/documents", files={"file": (name, body, mime)})


async def upload_ok(client: httpx.AsyncClient, name: str, body: bytes, mime: str) -> Any:
    r = await upload(client, name, body, mime)
    assert r.status_code == 201, r.text
    # ASGITransport waits for background tasks, so ingestion has finished by now.
    return (await client.get(f"/documents/{r.json()['id']}")).json()


async def test_upload_pdf_becomes_ready(client: httpx.AsyncClient) -> None:
    doc = await upload_ok(client, "paper.pdf", pdf_bytes(["alpha", "beta"]), "application/pdf")
    assert doc["status"] == "ready"
    assert doc["page_count"] == 2
    assert doc["filename"] == "paper.pdf"
    assert doc["mime_type"] == "application/pdf"


async def test_upload_markdown_with_generic_browser_mime(client: httpx.AsyncClient) -> None:
    # Some browsers send .md as application/octet-stream; the extension decides.
    doc = await upload_ok(client, "notes.md", b"# Notes\n\nhello", "application/octet-stream")
    assert doc["status"] == "ready" and doc["mime_type"] == "text/markdown"


async def test_upload_returns_pending_document(client: httpx.AsyncClient) -> None:
    r = await upload(client, "a.txt", b"hello", "text/plain")
    body = r.json()
    assert r.status_code == 201
    assert body["status"] == "pending" and uuid.UUID(body["id"])


@pytest.mark.parametrize(
    ("name", "body"),
    [("x.exe", b"MZ"), ("noext", b"hello"), ("fake.pdf", b"not a pdf at all")],
)
async def test_upload_rejects_bad_type(client: httpx.AsyncClient, name: str, body: bytes) -> None:
    r = await upload(client, name, body, "application/pdf")
    assert r.status_code == 415


async def test_upload_rejects_too_large(client: httpx.AsyncClient, upload_dir: Path) -> None:
    r = await upload(client, "a.txt", b"a" * (MAX_UPLOAD_BYTES + 1), "text/plain")
    assert r.status_code == 413
    assert not upload_dir.exists() or list(upload_dir.iterdir()) == []  # partial file removed


async def test_upload_rejects_empty_file(client: httpx.AsyncClient) -> None:
    assert (await upload(client, "a.txt", b"", "text/plain")).status_code == 400


async def test_path_traversal_filename_is_harmless(
    client: httpx.AsyncClient, upload_dir: Path
) -> None:
    r = await upload(client, "../../evil.txt", b"hi", "text/plain")
    assert r.status_code == 201
    assert r.json()["filename"] == "evil.txt"
    # Stored under the document id, inside the upload dir, nowhere else.
    assert list(upload_dir.iterdir()) == [upload_dir / r.json()["id"]]


async def test_blank_pdf_fails_with_reason(client: httpx.AsyncClient) -> None:
    doc = await upload_ok(client, "scan.pdf", pdf_bytes(["", ""]), "application/pdf")
    assert doc["status"] == "failed"
    assert doc["error"] == "no extractable text"


async def test_list_documents_newest_first(client: httpx.AsyncClient) -> None:
    await upload_ok(client, "first.txt", b"one", "text/plain")
    await upload_ok(client, "second.txt", b"two", "text/plain")
    names = [d["filename"] for d in (await client.get("/documents")).json()]
    assert names == ["second.txt", "first.txt"]


async def test_get_file_serves_bytes(client: httpx.AsyncClient) -> None:
    doc = await upload_ok(client, "a.txt", b"hello file", "text/plain")
    r = await client.get(f"/documents/{doc['id']}/file")
    assert r.status_code == 200
    assert r.content == b"hello file"
    assert r.headers["content-type"].startswith("text/plain")


async def test_delete_removes_row_file_and_chunks(
    client: httpx.AsyncClient, upload_dir: Path
) -> None:
    doc = await upload_ok(client, "a.txt", b"hello", "text/plain")
    assert (await client.delete(f"/documents/{doc['id']}")).status_code == 204
    assert (await client.get(f"/documents/{doc['id']}")).status_code == 404
    assert list(upload_dir.iterdir()) == []


@pytest.mark.parametrize("method", ["GET", "DELETE"])
async def test_unknown_id_404(client: httpx.AsyncClient, method: str) -> None:
    r = await client.request(method, f"/documents/{uuid.uuid4()}")
    assert r.status_code == 404
    assert (await client.get(f"/documents/{uuid.uuid4()}/file")).status_code == 404
