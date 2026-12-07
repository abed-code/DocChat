from pathlib import Path

import pymupdf
import pytest


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Build a real PDF in the test instead of committing binary fixtures."""
    doc = pymupdf.open()
    for body in pages:
        page = doc.new_page()
        if body:
            page.insert_text((72, 72), body)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    return write_pdf(tmp_path / "two.pdf", ["alpha page", "beta page"])


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    # Like a scanned PDF: pages exist but have no text layer.
    return write_pdf(tmp_path / "blank.pdf", ["", ""])
