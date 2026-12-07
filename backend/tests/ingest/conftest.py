from pathlib import Path

import pytest

from tests.pdfs import write_pdf


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    return write_pdf(tmp_path / "two.pdf", ["alpha page", "beta page"])


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    # Like a scanned PDF: pages exist but have no text layer.
    return write_pdf(tmp_path / "blank.pdf", ["", ""])
