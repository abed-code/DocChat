from collections.abc import AsyncIterator

import pytest
from pydantic import TypeAdapter

from app.pipelines.citations import resolve_citations
from app.pipelines.prompts import ANSWER_PROMPT, format_context
from app.pipelines.schemas import (
    REFUSAL,
    CitationsEvent,
    ContextEvent,
    DoneEvent,
    ErrorEvent,
    PipelineError,
    PipelineEvent,
    StepEvent,
    TokenEvent,
    collect,
)
from app.retrieval.hybrid import RetrievedChunk


async def stream(*events: PipelineEvent) -> AsyncIterator[PipelineEvent]:
    for e in events:
        yield e


def done(answer: str, refused: bool = False) -> DoneEvent:
    return DoneEvent(
        answer=answer,
        refused=refused,
        citation_errors=0,
        latency_ms=12,
        usage={"input_tokens": 10, "output_tokens": 5},
    )


async def test_collect_folds_stream_into_result(chunks3: list[RetrievedChunk]) -> None:
    _, cits, _ = resolve_citations("A [1].", chunks3)
    result = await collect(
        stream(
            StepEvent(name="retrieve", detail="3 chunks"),
            ContextEvent(chunks=chunks3),
            TokenEvent(text="A"),
            TokenEvent(text=" [1]."),
            CitationsEvent(citations=cits),
            done("A [1]."),
        )
    )
    assert result.answer == "A [1]."
    assert result.steps == ["retrieve"]
    assert result.retrieved == chunks3
    assert [c.n for c in result.citations] == [1]
    assert result.latency_ms == 12 and result.usage["input_tokens"] == 10


async def test_collect_keeps_last_context(chunks3: list[RetrievedChunk]) -> None:
    # The graph may retrieve twice (after a query rewrite); the eval scores the final one.
    result = await collect(
        stream(ContextEvent(chunks=chunks3), ContextEvent(chunks=chunks3[:1]), done("x"))
    )
    assert result.retrieved == chunks3[:1]


async def test_collect_raises_on_error_event() -> None:
    with pytest.raises(PipelineError, match="boom"):
        await collect(stream(StepEvent(name="retrieve", detail=""), ErrorEvent(message="boom")))


async def test_collect_raises_without_done() -> None:
    with pytest.raises(PipelineError, match="without a done event"):
        await collect(stream(TokenEvent(text="x")))


def test_events_round_trip_through_json(chunks3: list[RetrievedChunk]) -> None:
    # What the API sends and the frontend parses: `type` picks the event model.
    adapter: TypeAdapter[PipelineEvent] = TypeAdapter(PipelineEvent)
    for event in [TokenEvent(text="hi"), ContextEvent(chunks=chunks3), done("ok", refused=True)]:
        assert adapter.validate_json(event.model_dump_json()) == event


def test_format_context_numbers_sources(chunks3: list[RetrievedChunk]) -> None:
    ctx = format_context(chunks3)
    assert ctx.startswith("[1] (doc1.pdf, page 1)\nSource number 1")
    assert "\n\n[2] (doc2.pdf, page 2)\n" in ctx and "[3] (doc3.pdf, page 3)" in ctx


def test_answer_prompt_carries_refusal_and_inputs(chunks3: list[RetrievedChunk]) -> None:
    messages = ANSWER_PROMPT.format_messages(context=format_context(chunks3), question="Why?")
    system, human = messages[0].content, messages[-1].content
    assert REFUSAL in system  # the model must say exactly this when it can't answer
    assert "[1]" in str(human) and "Why?" in str(human)
