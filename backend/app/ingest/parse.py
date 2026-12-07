from dataclasses import dataclass
from pathlib import Path

import pymupdf

TEXT_TYPES = {"text/markdown", "text/plain"}


@dataclass(frozen=True)
class PageText:
    page: int  # 1-based
    text: str


class NoExtractableText(Exception):
    """The file has no text layer (e.g. a scanned PDF); there is nothing to index."""

    def __init__(self) -> None:
        super().__init__("no extractable text")


def parse_file(path: Path, mime_type: str) -> list[PageText]:
    if mime_type == "application/pdf":
        with pymupdf.open(path) as doc:  # type: ignore[no-untyped-call]  # pymupdf lacks hints
            pages = [PageText(i + 1, page.get_text()) for i, page in enumerate(doc)]
    elif mime_type in TEXT_TYPES:
        # errors="replace": a stray non-UTF-8 byte shouldn't fail the whole document.
        pages = [PageText(1, path.read_bytes().decode("utf-8", errors="replace"))]
    else:
        raise ValueError(f"unsupported mime type: {mime_type}")

    if not any(p.text.strip() for p in pages):
        raise NoExtractableText()
    return pages
