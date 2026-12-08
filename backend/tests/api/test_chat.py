import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk

from app.llm_fake import FAKE_ANSWER, ScriptedChat
from app.pipelines.schemas import REFUSAL
from tests.api.sse import sse_post


@pytest.fixture
async def ready_doc(client: httpx.AsyncClient) -> Any:
    body = b"Transformers rely on self-attention instead of recurrence."
    r = await client.post("/documents", files={"file": ("paper.txt", body, "text/plain")})
    doc = (await client.get(f"/documents/{r.json()['id']}")).json()
    assert doc["status"] == "ready"
    return doc


class ExplodingChat(ScriptedChat):
    """Fails while streaming, like a dropped connection to OpenAI."""

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        raise RuntimeError("upstream exploded: secret-internal-host:5432")


async def test_chat_streams_answer(client: httpx.AsyncClient, ready_doc: Any) -> None:
    events = await sse_post(client, "/chat", {"question": "what?", "pipeline": "baseline"})
    names = [e.event for e in events]
    assert names[0] == "step" and names[-2:] == ["citations", "done"]
    assert "token" in names
    assert "context" not in names  # internal event, not sent to clients

    done = events[-1].json()
    assert done["answer"] == FAKE_ANSWER and done["refused"] is False
    (citation,) = events[-2].json()["citations"]
    assert citation["document_id"] == ready_doc["id"] and citation["filename"] == "paper.txt"


async def test_chat_tokens_rebuild_answer(client: httpx.AsyncClient, ready_doc: Any) -> None:
    events = await sse_post(client, "/chat", {"question": "what?", "pipeline": "baseline"})
    streamed = "".join(e.json()["text"] for e in events if e.event == "token")
    assert streamed == FAKE_ANSWER


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
async def test_chat_rejects_bad_question(client: httpx.AsyncClient, question: str) -> None:
    r = await client.post("/chat", json={"question": question, "pipeline": "baseline"})
    assert r.status_code == 422


async def test_chat_rejects_unknown_pipeline(client: httpx.AsyncClient) -> None:
    r = await client.post("/chat", json={"question": "q", "pipeline": "magic"})
    assert r.status_code == 422


async def test_chat_graph_pipeline(client: httpx.AsyncClient, ready_doc: Any) -> None:
    events = await sse_post(client, "/chat", {"question": "what?", "pipeline": "graph"})
    steps = [e.json()["name"] for e in events if e.event == "step"]
    assert steps == ["retrieve", "grade_chunks", "generate", "check_grounding"]
    assert events[-1].event == "done" and events[-1].json()["answer"] == FAKE_ANSWER


@pytest.mark.parametrize("pipeline", ["baseline", "graph"])
async def test_chat_no_documents_refuses(client: httpx.AsyncClient, pipeline: str) -> None:
    events = await sse_post(client, "/chat", {"question": "q", "pipeline": pipeline})
    done = events[-1].json()
    assert done["refused"] is True and done["answer"] == REFUSAL


async def test_chat_llm_error_emits_error_event(
    app: FastAPI,
    client: httpx.AsyncClient,
    ready_doc: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app.state.answer_llm = ExplodingChat()
    with caplog.at_level(logging.ERROR):
        events = await sse_post(client, "/chat", {"question": "q", "pipeline": "baseline"})

    assert events[-1].event == "error"
    message = events[-1].json()["message"]
    assert "secret-internal-host" not in message  # no internals leak to the client
    assert "upstream exploded" in caplog.text  # ...but the server log has the details


async def test_chat_logs_one_summary_line(
    client: httpx.AsyncClient, ready_doc: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="app.api.chat"):
        await sse_post(client, "/chat", {"question": "q", "pipeline": "baseline"})
    (record,) = [r for r in caplog.records if r.name == "app.api.chat"]
    assert '"pipeline": "baseline"' in record.message and '"latency_ms"' in record.message
