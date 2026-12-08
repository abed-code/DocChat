from app.llm_fake import ScriptedChat
from app.pipelines.graph import GradeOut, GroundingOut, RewriteOut, make_graph
from app.pipelines.schemas import REFUSAL, ContextEvent, StepEvent, TokenEvent, collect
from app.retrieval.hybrid import RetrievedChunk
from tests.pipelines.conftest import StaticRetriever

GROUNDED = GroundingOut(grounded=True, reason="ok")
USAGE = {"input_tokens": 100, "output_tokens": 10}


async def test_graph_pipeline_events(chunks3: list[RetrievedChunk]) -> None:
    fast = ScriptedChat(responses=[GradeOut(relevant=[False, True, True]), GROUNDED])
    answer = ScriptedChat(responses=["A [2]."], usage=USAGE)
    events = [e async for e in make_graph(StaticRetriever(chunks=chunks3), fast, answer)("q")]

    steps = [(e.name, e.detail) for e in events if isinstance(e, StepEvent)]
    assert steps == [
        ("retrieve", "3 chunks"),
        ("grade_chunks", "grading 3 chunks → 2 relevant"),
        ("generate", "answer written"),
        ("check_grounding", "grounded"),
    ]
    assert isinstance(events[1], ContextEvent) and events[1].chunks == chunks3
    assert "".join(e.text for e in events if isinstance(e, TokenEvent)) == "A [2]."
    assert [e.type for e in events[-2:]] == ["citations", "done"]

    done = events[-1]
    assert done.type == "done" and done.answer == "A [2]." and not done.refused
    assert done.usage == USAGE  # counted from the model's own usage report
    # [2] numbers the *relevant* chunks, which the answer model saw: chunks3[2].
    (citation,) = events[-2].citations  # type: ignore[union-attr]
    assert citation.chunk_id == chunks3[2].chunk_id


async def test_graph_pipeline_regenerate_tells_client_to_clear(
    chunks3: list[RetrievedChunk],
) -> None:
    fast = ScriptedChat(
        responses=[
            GradeOut(relevant=[True] * 3),
            GroundingOut(grounded=False, reason="no"),
            GROUNDED,
        ]
    )
    answer = ScriptedChat(responses=["Wrong [1].", "Right [1]."])
    events = [e async for e in make_graph(StaticRetriever(chunks=chunks3), fast, answer)("q")]
    names = [e.type if not isinstance(e, StepEvent) else e.detail for e in events]
    clear = names.index("regenerating")
    after = "".join(e.text for e in events[clear:] if isinstance(e, TokenEvent))
    assert after == "Right [1]." and events[-1].answer == "Right [1]."  # type: ignore[union-attr]


async def test_graph_pipeline_rewrite_then_refuse(chunks3: list[RetrievedChunk]) -> None:
    fast = ScriptedChat(
        responses=[GradeOut(relevant=[False] * 3), RewriteOut(query="q2"), GradeOut(relevant=[])]
    )
    r = await collect(make_graph(StaticRetriever(chunks=chunks3), fast, ScriptedChat())("q"))
    assert r.refused and r.answer == REFUSAL and r.citations == []
    assert r.steps == [
        "retrieve",
        "grade_chunks",
        "rewrite_query",
        "retrieve",
        "grade_chunks",
        "refuse",
    ]
    assert r.retrieved == chunks3  # the eval scores the last search


async def test_graph_pipeline_no_chunks_refuses_without_llm() -> None:  # Review Focus 1
    fast, answer = ScriptedChat(), ScriptedChat()
    r = await collect(make_graph(StaticRetriever(chunks=[]), fast, answer)("q"))
    assert r.refused and r.answer == REFUSAL
    assert fast.prompts == [] and answer.prompts == []
