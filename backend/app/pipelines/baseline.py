"""Pipeline A: retrieve -> answer. The control group the LangGraph pipeline must beat."""

import time
from collections.abc import AsyncIterator

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.retrievers import BaseRetriever

from app.pipelines.citations import resolve_citations
from app.pipelines.prompts import ANSWER_PROMPT, format_context
from app.pipelines.schemas import (
    REFUSAL,
    CitationsEvent,
    ContextEvent,
    DoneEvent,
    Pipeline,
    PipelineEvent,
    StepEvent,
    TokenEvent,
)
from app.retrieval.hybrid import RetrievedChunk, to_retrieved


def is_refusal(answer: str) -> bool:
    # startswith: a model may refuse and then add a sentence; that's still a refusal.
    return answer.strip().startswith(REFUSAL)


def add_usage(total: dict[str, int], chunk: AIMessageChunk) -> None:
    if chunk.usage_metadata:  # only the last chunk of an OpenAI stream carries it
        total["input_tokens"] += chunk.usage_metadata["input_tokens"]
        total["output_tokens"] += chunk.usage_metadata["output_tokens"]


async def stream_answer(
    llm: BaseChatModel, question: str, chunks: list[RetrievedChunk], usage: dict[str, int]
) -> AsyncIterator[str]:
    """Stream the answer text for `question` from `chunks`, adding token counts to `usage`."""
    chain = ANSWER_PROMPT | llm
    async for chunk in chain.astream({"context": format_context(chunks), "question": question}):
        assert isinstance(chunk, AIMessageChunk)
        add_usage(usage, chunk)
        if chunk.text:  # skip the empty closing chunk
            yield chunk.text


async def finish(
    answer: str, chunks: list[RetrievedChunk], started: float, usage: dict[str, int]
) -> AsyncIterator[PipelineEvent]:
    """Validate citations and emit the closing events (shared with the graph pipeline)."""
    cleaned, citations, errors = resolve_citations(answer, chunks)
    refused = is_refusal(cleaned)
    yield CitationsEvent(citations=[] if refused else citations)
    yield DoneEvent(
        answer=cleaned,
        refused=refused,
        citation_errors=errors,
        latency_ms=int((time.perf_counter() - started) * 1000),
        usage=usage,
    )


def make_baseline(retriever: BaseRetriever, llm: BaseChatModel) -> Pipeline:
    async def run(question: str) -> AsyncIterator[PipelineEvent]:
        started = time.perf_counter()
        usage = {"input_tokens": 0, "output_tokens": 0}

        chunks = to_retrieved(await retriever.ainvoke(question))
        yield StepEvent(name="retrieve", detail=f"{len(chunks)} chunks")
        yield ContextEvent(chunks=chunks)

        if not chunks:  # nothing to answer from: refusing is certain, so skip the LLM
            answer = REFUSAL
            yield TokenEvent(text=REFUSAL)
        else:
            parts: list[str] = []
            async for text in stream_answer(llm, question, chunks, usage):
                parts.append(text)
                yield TokenEvent(text=text)
            answer = "".join(parts)

        async for event in finish(answer, chunks, started, usage):
            yield event

    return run
