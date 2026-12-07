from app.pipelines.citations import resolve_citations
from app.retrieval.hybrid import RetrievedChunk


def test_valid_markers_resolve(chunks3: list[RetrievedChunk]) -> None:
    text, cits, errs = resolve_citations("A [1]. B [3].", chunks3)
    assert text == "A [1]. B [3]."
    assert [c.n for c in cits] == [1, 3]
    assert errs == 0


def test_citation_points_at_the_right_chunk(chunks3: list[RetrievedChunk]) -> None:
    _, (cit,), _ = resolve_citations("B [2].", chunks3)
    src = chunks3[1]
    assert (cit.chunk_id, cit.document_id, cit.filename, cit.page) == (
        src.chunk_id,
        src.document_id,
        "doc2.pdf",
        2,
    )
    assert (cit.char_start, cit.char_end) == (src.char_start, src.char_end)
    assert cit.snippet == src.text[:300]


def test_out_of_range_markers_stripped(chunks3: list[RetrievedChunk]) -> None:
    text, cits, errs = resolve_citations("A [0] and [7].", chunks3)
    assert text == "A and."  # marker and the whitespace before it are removed
    assert cits == []
    assert errs == 2


def test_grouped_markers(chunks3: list[RetrievedChunk]) -> None:
    text, cits, errs = resolve_citations("A [1, 2].", chunks3)
    assert [c.n for c in cits] == [1, 2]
    assert text == "A [1, 2]." and errs == 0


def test_grouped_marker_drops_only_invalid_numbers(chunks3: list[RetrievedChunk]) -> None:
    text, cits, errs = resolve_citations("A [2,9].", chunks3)
    assert text == "A [2]."
    assert [c.n for c in cits] == [2] and errs == 1


def test_repeated_marker_cited_once(chunks3: list[RetrievedChunk]) -> None:
    text, cits, _ = resolve_citations("A [1][1]. B [1].", chunks3)
    assert [c.n for c in cits] == [1]
    assert text == "A [1][1]. B [1]."


def test_citations_ordered_by_first_appearance(chunks3: list[RetrievedChunk]) -> None:
    _, cits, _ = resolve_citations("X [3]. Y [1]. Z [3].", chunks3)
    assert [c.n for c in cits] == [3, 1]


def test_no_chunks_means_every_marker_is_invalid() -> None:
    text, cits, errs = resolve_citations("Made up [1].", [])
    assert (text, cits, errs) == ("Made up.", [], 1)


def test_no_markers(chunks3: list[RetrievedChunk]) -> None:
    assert resolve_citations("Plain answer.", chunks3) == ("Plain answer.", [], 0)
