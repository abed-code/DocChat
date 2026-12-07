"""The contract every pipeline follows: question in, a stream of events out."""

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.retrieval.hybrid import RetrievedChunk

REFUSAL = "I don't know based on the provided documents."


class Citation(BaseModel):
    n: int  # the [n] marker in the answer
    chunk_id: UUID
    document_id: UUID
    filename: str
    page: int
    char_start: int
    char_end: int
    snippet: str  # first 300 chars of the chunk, for previews and highlighting


class StepEvent(BaseModel):
    type: Literal["step"] = "step"
    name: str  # e.g. "retrieve", "grade_chunks"
    detail: str  # human-readable, e.g. "6 chunks"


class ContextEvent(BaseModel):
    """The chunks a pipeline retrieved. Internal: the eval reads it, the API doesn't send it."""

    type: Literal["context"] = "context"
    chunks: list[RetrievedChunk]


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    text: str


class CitationsEvent(BaseModel):
    type: Literal["citations"] = "citations"
    citations: list[Citation]


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    answer: str  # final, cleaned answer: replaces whatever was streamed
    refused: bool
    citation_errors: int
    latency_ms: int
    usage: dict[str, int]  # input_tokens / output_tokens


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


# `type` tells pydantic (and the frontend) which event model a JSON object is.
PipelineEvent = Annotated[
    StepEvent | ContextEvent | TokenEvent | CitationsEvent | DoneEvent | ErrorEvent,
    Field(discriminator="type"),
]

Pipeline = Callable[[str], AsyncIterator[PipelineEvent]]


class PipelineError(Exception):
    pass


@dataclass
class PipelineResult:
    answer: str
    refused: bool
    citations: list[Citation]
    citation_errors: int
    latency_ms: int
    usage: dict[str, int]
    steps: list[str] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)


async def collect(events: AsyncIterator[PipelineEvent]) -> PipelineResult:
    """Fold a pipeline's event stream into one result (used by the eval and by tests)."""
    steps: list[str] = []
    retrieved: list[RetrievedChunk] = []
    citations: list[Citation] = []
    async for event in events:
        match event:
            case StepEvent():
                steps.append(event.name)
            case ContextEvent():
                retrieved = event.chunks  # keep the last retrieval (the graph may retry)
            case CitationsEvent():
                citations = event.citations
            case ErrorEvent():
                raise PipelineError(event.message)
            case DoneEvent():
                return PipelineResult(
                    answer=event.answer,
                    refused=event.refused,
                    citations=citations,
                    citation_errors=event.citation_errors,
                    latency_ms=event.latency_ms,
                    usage=event.usage,
                    steps=steps,
                    retrieved=retrieved,
                )
    raise PipelineError("pipeline ended without a done event")
