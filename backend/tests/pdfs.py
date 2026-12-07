from pathlib import Path

import pymupdf


def pdf_bytes(pages: list[str]) -> bytes:
    """Build a real PDF in the test instead of committing binary fixtures."""
    doc = pymupdf.open()
    for body in pages:
        page = doc.new_page()
        if body:
            page.insert_text((72, 72), body)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def write_pdf(path: Path, pages: list[str]) -> Path:
    path.write_bytes(pdf_bytes(pages))
    return path
