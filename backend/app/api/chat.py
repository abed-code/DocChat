import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, StringConstraints
from sse_starlette import EventSourceResponse, ServerSentEvent

from app.pipelines.registry import PipelineName, build_pipeline
from app.pipelines.schemas import ContextEvent, DoneEvent, ErrorEvent, Pipeline, StepEvent
from app.retrieval.hybrid import HybridRetriever, SearchMode

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
CLIENT_ERROR = "Something went wrong while answering. Please try again."


class ChatRequest(BaseModel):
    question: Question
    pipeline: PipelineName = "graph"
    retrieval_mode: SearchMode = "hybrid"


async def stream_events(pipeline: Pipeline, request: ChatRequest) -> AsyncIterator[ServerSentEvent]:
    steps: list[str] = []
    try:
        async for event in pipeline(request.question):
            if isinstance(event, ContextEvent):
                continue  # eval-only: full chunk texts, too big and useless for the browser
            if isinstance(event, StepEvent):
                steps.append(event.name)
            if isinstance(event, DoneEvent):
                # One structured line per answered question: easy to grep, chart, alert on.
                log.info(
                    json.dumps(
                        {
                            "event": "chat",
                            "pipeline": request.pipeline,
                            "retrieval_mode": request.retrieval_mode,
                            "steps": steps,
                            "refused": event.refused,
                            "citation_errors": event.citation_errors,
                            "latency_ms": event.latency_ms,
                            "usage": event.usage,
                        }
                    )
                )
            yield ServerSentEvent(event=event.type, data=event.model_dump_json())
    except Exception:
        # Headers (200) are already sent, so the error travels as an event. Details stay in
        # the server log; the client gets a generic message that leaks nothing internal.
        log.exception("chat pipeline failed")
        error = ErrorEvent(message=CLIENT_ERROR)
        yield ServerSentEvent(event=error.type, data=error.model_dump_json())


@router.post("/chat")
async def chat(body: ChatRequest, request: Request) -> EventSourceResponse:
    state = request.app.state
    retriever = HybridRetriever(
        session_factory=state.session_factory,
        embeddings=state.embeddings,
        mode=body.retrieval_mode,
    )
    try:
        pipeline = build_pipeline(
            body.pipeline,
            retriever=retriever,
            answer_llm=state.answer_llm,
            fast_llm=state.fast_llm,
        )
    except NotImplementedError as e:
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, str(e)) from e
    return EventSourceResponse(stream_events(pipeline, body))
