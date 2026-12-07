import tiktoken

from app.ingest.chunk import chunk_pages
from app.ingest.parse import PageText

LONG = "\n\n".join(" ".join(f"word{p}_{i}" for i in range(40)) for p in range(12))
enc = tiktoken.get_encoding("cl100k_base")


def test_chunk_offsets_slice_back_to_text() -> None:
    pages = [PageText(1, LONG), PageText(2, "short page")]
    chunks = chunk_pages(pages, chunk_tokens=50, overlap=10)

    assert len(chunks) > 2
    for c in chunks:
        # The core guarantee behind clickable, highlightable citations.
        assert pages[c.page - 1].text[c.char_start : c.char_end] == c.text
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].page == 2 and chunks[-1].text == "short page"


def test_chunks_respect_token_limit() -> None:
    chunks = chunk_pages([PageText(1, LONG)], chunk_tokens=50, overlap=10)
    assert all(len(enc.encode(c.text)) <= 50 for c in chunks)


def test_consecutive_chunks_overlap() -> None:
    one_paragraph = " ".join(f"w{i}" for i in range(300))  # no paragraph breaks to split on
    chunks = chunk_pages([PageText(1, one_paragraph)], chunk_tokens=50, overlap=10)
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.char_start < prev.char_end


def test_chunk_never_crosses_pages() -> None:
    chunks = chunk_pages([PageText(1, "end of one"), PageText(2, "start of two")])
    assert [(c.page, c.text) for c in chunks] == [(1, "end of one"), (2, "start of two")]


def test_chunk_skips_blank_pages() -> None:
    chunks = chunk_pages([PageText(1, "   \n "), PageText(2, "hi")])
    assert [c.page for c in chunks] == [2]
    assert chunks[0].ordinal == 0


def test_chunk_no_pages() -> None:
    assert chunk_pages([]) == []


def test_repeated_text_gets_distinct_offsets() -> None:
    # Identical paragraphs must map to their own positions, not all to the first one.
    para = " ".join(f"same{i}" for i in range(45))
    page = PageText(1, f"{para}\n\n{para}\n\n{para}")
    chunks = chunk_pages([page], chunk_tokens=60, overlap=0)
    starts = [c.char_start for c in chunks]
    assert starts == sorted(set(starts))
    for c in chunks:
        assert page.text[c.char_start : c.char_end] == c.text
