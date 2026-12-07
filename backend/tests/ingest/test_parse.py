from pathlib import Path

import pytest

from app.ingest.parse import NoExtractableText, PageText, parse_file


def test_parse_pdf_pages(two_page_pdf: Path) -> None:
    pages = parse_file(two_page_pdf, "application/pdf")
    assert [p.page for p in pages] == [1, 2]
    assert "alpha" in pages[0].text
    assert "beta" in pages[1].text


def test_parse_blank_pdf_raises(blank_pdf: Path) -> None:
    with pytest.raises(NoExtractableText):
        parse_file(blank_pdf, "application/pdf")


@pytest.mark.parametrize("mime", ["text/markdown", "text/plain"])
def test_parse_text_is_single_page(tmp_path: Path, mime: str) -> None:
    f = tmp_path / "notes"
    f.write_text("# Title\n\nSome notes.", encoding="utf-8")
    assert parse_file(f, mime) == [PageText(page=1, text="# Title\n\nSome notes.")]


def test_parse_text_with_invalid_utf8_does_not_crash(tmp_path: Path) -> None:
    f = tmp_path / "latin1.txt"
    f.write_bytes("café".encode("latin-1"))
    assert parse_file(f, "text/plain")[0].text.startswith("caf")


def test_parse_blank_text_raises(tmp_path: Path) -> None:
    f = tmp_path / "empty.txt"
    f.write_text("  \n\n ", encoding="utf-8")
    with pytest.raises(NoExtractableText):
        parse_file(f, "text/plain")


def test_parse_unsupported_type_raises(tmp_path: Path) -> None:
    f = tmp_path / "x.bin"
    f.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="unsupported"):
        parse_file(f, "application/octet-stream")
