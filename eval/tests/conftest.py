from uuid import uuid4

from app.pipelines.schemas import PipelineResult
from app.retrieval.hybrid import RetrievedChunk

from docchat_eval.dataset import EvalItem


def rc(filename: str = "a.pdf", page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename=filename,
        page=page,
        char_start=0,
        char_end=4,
        text="text",
        score=0.0,
    )


def item(answerable: bool = True, **kw: object) -> EvalItem:
    fields: dict[str, object] = {"id": "q1", "question": "Q?", "answerable": answerable}
    if answerable:
        fields |= {"reference_answer": "A.", "source_doc": "a.pdf", "source_pages": [3]}
    return EvalItem.model_validate(fields | kw)


def result(refused: bool = False, **kw: object) -> PipelineResult:
    fields: dict = dict(
        answer="An answer [1].",
        refused=refused,
        citations=[],
        citation_errors=0,
        latency_ms=100,
        usage={"input_tokens": 1000, "output_tokens": 100},
    )
    return PipelineResult(**(fields | kw))
