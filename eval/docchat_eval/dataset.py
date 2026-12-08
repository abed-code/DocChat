from pathlib import Path

from pydantic import BaseModel, model_validator


class EvalItem(BaseModel):
    id: str
    question: str
    reference_answer: str | None = None
    source_doc: str | None = None
    source_pages: list[int] = []  # an answer may span pages: a chunk from any of them is a hit
    answerable: bool

    @model_validator(mode="after")
    def sources_match_answerable(self) -> "EvalItem":
        has_sources = bool(self.reference_answer and self.source_doc and self.source_pages)
        has_any = bool(self.reference_answer or self.source_doc or self.source_pages)
        if self.answerable and not has_sources:
            raise ValueError(f"{self.id}: answerable items need reference, doc and pages")
        if not self.answerable and has_any:
            raise ValueError(f"{self.id}: unanswerable items must not have a reference or source")
        return self


def load_dataset(path: Path) -> list[EvalItem]:
    """One JSON object per line. Raises ValueError (pydantic's included) on any bad item."""
    items = [EvalItem.model_validate_json(line) for line in path.read_text().splitlines() if line]
    seen: set[str] = set()
    for i in items:
        if i.id in seen:
            raise ValueError(f"duplicate id: {i.id}")
        seen.add(i.id)
    return items
