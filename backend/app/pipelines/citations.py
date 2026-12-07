import re

from app.pipelines.schemas import Citation
from app.retrieval.hybrid import RetrievedChunk

# Optional leading whitespace, then [n] or [n, m, ...]
MARKER = re.compile(r"(\s*)\[(\d+(?:\s*,\s*\d+)*)\]")


def resolve_citations(answer: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation], int]:
    """Keep markers that point at a retrieved chunk, strip the rest.

    Returns (cleaned answer, citations in order of first use, number of invalid markers).
    shortcut: a literal like "[2019]" in an answer counts as an invalid marker; fine for
    model answers that are told to use [n] only for sources.
    """
    used: list[int] = []
    invalid = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal invalid
        leading_space, group = match.groups()
        numbers = [int(x) for x in group.split(",")]
        valid = [n for n in numbers if 1 <= n <= len(chunks)]
        invalid += len(numbers) - len(valid)
        used.extend(n for n in valid if n not in used)
        if not valid:
            return ""  # drop the marker and the space before it: "A [7]." -> "A."
        return f"{leading_space}[{', '.join(map(str, valid))}]"

    cleaned = MARKER.sub(replace, answer).strip()
    citations = [_citation(n, chunks[n - 1]) for n in used]  # [n] is 1-based
    return cleaned, citations, invalid


def _citation(n: int, chunk: RetrievedChunk) -> Citation:
    return Citation(
        n=n,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        filename=chunk.filename,
        page=chunk.page,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        snippet=chunk.text[:300],
    )
