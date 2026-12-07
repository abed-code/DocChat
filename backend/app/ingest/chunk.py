from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingest.parse import PageText


@dataclass(frozen=True)
class ChunkDraft:
    """A chunk before it has an embedding or a database id."""

    ordinal: int  # position within the document, across all pages
    page: int
    char_start: int  # offsets into that page's text: page.text[char_start:char_end] == text
    char_end: int
    text: str


def chunk_pages(
    pages: list[PageText], chunk_tokens: int = 800, overlap: int = 100
) -> list[ChunkDraft]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_tokens,
        chunk_overlap=overlap,
    )
    drafts: list[ChunkDraft] = []
    # Split page by page so a chunk never spans two pages (one page per citation).
    for page in pages:
        # We locate offsets ourselves: LangChain's add_start_index treats a token overlap as
        # characters and misses. Pieces come in order, so search after the previous start.
        start = -1
        for piece in splitter.split_text(page.text):
            start = page.text.find(piece, start + 1)
            if start == -1:  # can't happen for in-order substrings; fail loudly if it does
                raise RuntimeError(f"chunk not found in page {page.page} text")
            drafts.append(
                ChunkDraft(
                    ordinal=len(drafts),
                    page=page.page,
                    char_start=start,
                    char_end=start + len(piece),
                    text=piece,
                )
            )
    return drafts
