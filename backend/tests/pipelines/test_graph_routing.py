from typing import Any

from app.llm_fake import ScriptedChat
from app.pipelines.graph import (
    GradeOut,
    GraphState,
    GroundingOut,
    RewriteOut,
    build_graph,
    initial_state,
    route_after_grading,
    route_after_grounding,
)
from app.pipelines.schemas import REFUSAL
from app.retrieval.hybrid import RetrievedChunk
from tests.pipelines.conftest import StaticRetriever, make_chunk


def st(relevant: int = 0, chunks: int = 6, **kw: Any) -> GraphState:
    state = initial_state("q")
    state.update(
        chunks=[make_chunk(n) for n in range(1, chunks + 1)],
        relevant=[make_chunk(n) for n in range(1, relevant + 1)],
        **kw,
    )
    return state


def test_route_after_grading() -> None:
    assert route_after_grading(st(relevant=2, attempts=1)) == "generate"
    assert route_after_grading(st(relevant=1, attempts=1)) == "rewrite_query"
    assert route_after_grading(st(relevant=0, attempts=2)) == "refuse"
    # The whole search returned 1 chunk (a tiny corpus) and it's relevant: answer from it.
    assert route_after_grading(st(relevant=1, chunks=1, attempts=1)) == "generate"
    assert route_after_grading(st(relevant=0, chunks=1, attempts=1)) == "rewrite_query"
    # Nothing searchable at all: a new query can't help, so don't spend an LLM call on it.
    assert route_after_grading(st(relevant=0, chunks=0, attempts=1)) == "refuse"


def test_route_after_grounding() -> None:
    assert route_after_grounding(st(grounded=True, generations=1)) == "end"
    assert route_after_grounding(st(grounded=False, generations=1)) == "generate"
    assert route_after_grounding(st(grounded=False, generations=2)) == "refuse"


async def test_happy_path(chunks3: list[RetrievedChunk]) -> None:
    fast = ScriptedChat(
        responses=[GradeOut(relevant=[True, True, False]), GroundingOut(grounded=True, reason="ok")]
    )
    answer = ScriptedChat(responses=["A [1]."])
    graph = build_graph(StaticRetriever(chunks=chunks3), fast, answer)
    out = await graph.ainvoke(initial_state("q"))
    assert out["answer"] == "A [1]." and not out["refused"]
    assert out["relevant"] == chunks3[:2] and out["attempts"] == 1
    # The answer model only sees the chunks graded relevant.
    assert "doc2.pdf" in answer.prompts[0] and "doc3.pdf" not in answer.prompts[0]


async def test_rewrite_then_refuse(chunks3: list[RetrievedChunk]) -> None:
    fast = ScriptedChat(
        responses=[
            GradeOut(relevant=[False] * 3),
            RewriteOut(query="q2"),
            GradeOut(relevant=[True, False, False]),
        ]
    )
    graph = build_graph(StaticRetriever(chunks=chunks3), fast, ScriptedChat(responses=[]))
    out = await graph.ainvoke(initial_state("original question"))
    assert out["refused"] and out["answer"] == REFUSAL
    assert out["attempts"] == 2 and out["query"] == "q2"
    # The rewrite prompt shows the question and the query that didn't work.
    rewrite_prompt = fast.prompts[1]
    assert "original question" in rewrite_prompt


async def test_rewrite_then_answer(chunks3: list[RetrievedChunk]) -> None:
    fast = ScriptedChat(
        responses=[
            GradeOut(relevant=[True]),  # too short: missing verdicts count as not relevant
            RewriteOut(query="q2"),
            GradeOut(relevant=[True, True, True]),
            GroundingOut(grounded=True, reason="ok"),
        ]
    )
    graph = build_graph(StaticRetriever(chunks=chunks3), fast, ScriptedChat(responses=["A [3]."]))
    out = await graph.ainvoke(initial_state("q"))
    assert out["answer"] == "A [3]." and out["attempts"] == 2 and not out["refused"]


async def test_ungrounded_regenerates_then_refuses(chunks3: list[RetrievedChunk]) -> None:
    fast = ScriptedChat(
        responses=[
            GradeOut(relevant=[True, True, True]),
            GroundingOut(grounded=False, reason="claim 2 unsupported"),
            GroundingOut(grounded=False, reason="still unsupported"),
        ]
    )
    answer = ScriptedChat(responses=["Made up [1].", "Still made up [2]."])
    graph = build_graph(StaticRetriever(chunks=chunks3), fast, answer)
    out = await graph.ainvoke(initial_state("q"))
    assert out["refused"] and out["answer"] == REFUSAL and out["generations"] == 2


async def test_model_refusal_skips_grounding_check(chunks3: list[RetrievedChunk]) -> None:
    fast = ScriptedChat(responses=[GradeOut(relevant=[True, True, True])])  # no grounding reply
    graph = build_graph(StaticRetriever(chunks=chunks3), fast, ScriptedChat(responses=[REFUSAL]))
    out = await graph.ainvoke(initial_state("q"))
    assert out["refused"] and out["answer"] == REFUSAL


async def test_no_chunks_refuses_without_any_llm_call() -> None:  # Review Focus 1
    fast, answer = ScriptedChat(responses=[]), ScriptedChat(responses=[])
    out = await build_graph(StaticRetriever(chunks=[]), fast, answer).ainvoke(initial_state("q"))
    assert out["refused"] and out["answer"] == REFUSAL
    assert fast.prompts == [] and answer.prompts == []
