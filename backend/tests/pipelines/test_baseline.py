from app.llm_fake import ScriptedChat
from app.pipelines.baseline import make_baseline
from app.pipelines.schemas import REFUSAL, collect
from app.retrieval.hybrid import RetrievedChunk
from tests.pipelines.conftest import StaticRetriever


async def test_baseline_answers_with_citations(chunks3: list[RetrievedChunk]) -> None:
    llm = ScriptedChat(responses=["Paris [2]."])
    pipeline = make_baseline(StaticRetriever(chunks=chunks3), llm)
    r = await collect(pipeline("capital?"))
    assert r.answer == "Paris [2]."
    assert [c.n for c in r.citations] == [2]
    assert r.citations[0].chunk_id == chunks3[1].chunk_id
    assert not r.refused and r.citation_errors == 0
    assert r.retrieved == chunks3
    assert r.steps == ["retrieve"]


async def test_baseline_event_order(chunks3: list[RetrievedChunk]) -> None:
    pipeline = make_baseline(StaticRetriever(chunks=chunks3), ScriptedChat(responses=["x y [1]"]))
    types = [e.type async for e in pipeline("q")]
    assert types[:2] == ["step", "context"]
    assert types[2:-2] == ["token", "token", "token"]  # streamed word by word, no empty tokens
    assert types[-2:] == ["citations", "done"]


async def test_baseline_sends_question_and_numbered_sources(
    chunks3: list[RetrievedChunk],
) -> None:
    llm = ScriptedChat(responses=["ok [1]"])
    await collect(make_baseline(StaticRetriever(chunks=chunks3), llm)("Why is the sky blue?"))
    (prompt,) = llm.prompts
    assert "Why is the sky blue?" in prompt
    assert "[1] (doc1.pdf, page 1)" in prompt and "[3] (doc3.pdf, page 3)" in prompt


async def test_baseline_no_chunks_refuses_without_llm() -> None:
    llm = ScriptedChat(responses=[])  # any LLM call would fail the test
    r = await collect(make_baseline(StaticRetriever(chunks=[]), llm)("q"))
    assert r.refused and r.answer == REFUSAL
    assert llm.prompts == []


async def test_baseline_model_refusal_detected(chunks3: list[RetrievedChunk]) -> None:
    llm = ScriptedChat(responses=[REFUSAL])
    r = await collect(make_baseline(StaticRetriever(chunks=chunks3), llm)("q"))
    assert r.refused and r.citations == []


async def test_baseline_refusal_with_extra_sentence_still_refused(
    chunks3: list[RetrievedChunk],
) -> None:
    llm = ScriptedChat(responses=[f"{REFUSAL} The sources only cover cats."])
    r = await collect(make_baseline(StaticRetriever(chunks=chunks3), llm)("q"))
    assert r.refused


async def test_baseline_strips_invented_citation(chunks3: list[RetrievedChunk]) -> None:
    llm = ScriptedChat(responses=["Real [1]. Invented [9]."])
    r = await collect(make_baseline(StaticRetriever(chunks=chunks3), llm)("q"))
    assert r.answer == "Real [1]. Invented."
    assert r.citation_errors == 1


async def test_baseline_reports_usage_and_latency(chunks3: list[RetrievedChunk]) -> None:
    llm = ScriptedChat(responses=["a [1]"], usage={"input_tokens": 120, "output_tokens": 7})
    r = await collect(make_baseline(StaticRetriever(chunks=chunks3), llm)("q"))
    assert r.usage == {"input_tokens": 120, "output_tokens": 7}
    assert r.latency_ms >= 0
