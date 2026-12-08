"""Pipeline B: corrective RAG as a LangGraph state machine.

retrieve -> grade_chunks -> generate -> check_grounding, with two loops:
too few relevant chunks -> rewrite_query and search again (once), and an ungrounded answer ->
generate again (once). When a loop runs out, refuse instead of guessing.
"""

import time
from collections.abc import AsyncIterator
from typing import Any, Literal, TypedDict

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from app.pipelines.baseline import finish, is_refusal, stream_answer
from app.pipelines.graph_prompts import GRADE_PROMPT, GROUNDING_PROMPT, REWRITE_PROMPT
from app.pipelines.prompts import format_context
from app.pipelines.schemas import (
    REFUSAL,
    ContextEvent,
    Pipeline,
    PipelineEvent,
    StepEvent,
    TokenEvent,
)
from app.retrieval.hybrid import RetrievedChunk, to_retrieved

MIN_RELEVANT = 2  # "enough" relevant chunks to answer from
MAX_ATTEMPTS = 2  # searches: the original question + one rewrite
MAX_GENERATIONS = 2  # answers: the first + one regenerate after a failed grounding check


class GraphState(TypedDict):
    question: str
    query: str  # what was last searched for: the question itself, then the rewrite
    attempts: int
    chunks: list[RetrievedChunk]
    relevant: list[RetrievedChunk]
    answer: str
    grounded: bool | None
    generations: int
    refused: bool


class RewriteOut(BaseModel):
    query: str


class GradeOut(BaseModel):
    relevant: list[bool]  # one verdict per source, same order


class GroundingOut(BaseModel):
    grounded: bool
    reason: str


def initial_state(question: str) -> GraphState:
    return GraphState(
        question=question,
        query=question,  # search first with the question as asked: no LLM call up front
        attempts=0,
        chunks=[],
        relevant=[],
        answer="",
        grounded=None,
        generations=0,
        refused=False,
    )


def route_after_grading(state: GraphState) -> Literal["generate", "rewrite_query", "refuse"]:
    # A corpus smaller than MIN_RELEVANT chunks (one short note) must still be answerable.
    needed = min(MIN_RELEVANT, len(state["chunks"]))
    if state["relevant"] and len(state["relevant"]) >= needed:
        return "generate"
    if state["chunks"] and state["attempts"] < MAX_ATTEMPTS:
        return "rewrite_query"
    # Out of attempts, or nothing searchable at all (no ready documents): no query can help.
    return "refuse"


def route_after_grounding(state: GraphState) -> Literal["end", "generate", "refuse"]:
    if state["grounded"]:
        return "end"
    if state["generations"] < MAX_GENERATIONS:
        return "generate"
    return "refuse"


def build_graph(
    retriever: BaseRetriever, fast_llm: BaseChatModel, answer_llm: BaseChatModel
) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
    # Nodes return only the keys they change; LangGraph merges them into the state.

    async def retrieve(state: GraphState) -> dict[str, Any]:
        chunks = to_retrieved(await retriever.ainvoke(state["query"]))
        return {"chunks": chunks, "attempts": state["attempts"] + 1}

    async def grade_chunks(state: GraphState) -> dict[str, Any]:
        chunks = state["chunks"]
        if not chunks:
            return {"relevant": []}
        # One batched call grades every chunk: 1 round trip instead of 6.
        grader = GRADE_PROMPT | fast_llm.with_structured_output(GradeOut)
        out = await grader.ainvoke(
            {"question": state["question"], "context": format_context(chunks)}
        )
        assert isinstance(out, GradeOut)
        # zip stops at the shorter list: missing verdicts count as not relevant.
        return {"relevant": [c for c, ok in zip(chunks, out.relevant, strict=False) if ok]}

    async def rewrite_query(state: GraphState) -> dict[str, Any]:
        rewriter = REWRITE_PROMPT | fast_llm.with_structured_output(RewriteOut)
        out = await rewriter.ainvoke({"question": state["question"], "query": state["query"]})
        assert isinstance(out, RewriteOut)
        return {"query": out.query}

    async def generate(state: GraphState) -> dict[str, Any]:
        usage = {"input_tokens": 0, "output_tokens": 0}  # unused: make_graph's callback counts
        parts = [
            t async for t in stream_answer(answer_llm, state["question"], state["relevant"], usage)
        ]
        return {"answer": "".join(parts), "generations": state["generations"] + 1}

    async def check_grounding(state: GraphState) -> dict[str, Any]:
        if is_refusal(state["answer"]):  # the model already declined: nothing to fact-check
            return {"grounded": True, "refused": True, "answer": REFUSAL}
        checker = GROUNDING_PROMPT | fast_llm.with_structured_output(GroundingOut)
        out = await checker.ainvoke(
            {"context": format_context(state["relevant"]), "answer": state["answer"]}
        )
        assert isinstance(out, GroundingOut)
        return {"grounded": out.grounded}

    async def refuse(state: GraphState) -> dict[str, Any]:
        return {"answer": REFUSAL, "refused": True}

    graph = StateGraph(GraphState)
    for node in (retrieve, grade_chunks, rewrite_query, generate, check_grounding, refuse):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_chunks")
    graph.add_conditional_edges("grade_chunks", route_after_grading)
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "check_grounding")
    graph.add_conditional_edges(
        "check_grounding",
        route_after_grounding,
        {"end": END, "generate": "generate", "refuse": "refuse"},
    )
    graph.add_edge("refuse", END)
    return graph.compile()


def _detail(node: str, state: GraphState) -> str:
    """The human-readable progress line the UI shows for each finished node."""
    match node:
        case "retrieve":
            n = len(state["chunks"])
            return f"{n} chunks" if state["attempts"] == 1 else f'{n} chunks for "{state["query"]}"'
        case "grade_chunks":
            return f"grading {len(state['chunks'])} chunks → {len(state['relevant'])} relevant"
        case "rewrite_query":
            return f'new query: "{state["query"]}"'
        case "generate":
            return "answer written"
        case "check_grounding":
            if state["refused"]:
                return "model declined to answer"
            return "grounded" if state["grounded"] else "not grounded"
        case _:
            return "not enough support in the documents"


def make_graph(
    retriever: BaseRetriever, fast_llm: BaseChatModel, answer_llm: BaseChatModel
) -> Pipeline:
    graph = build_graph(retriever, fast_llm, answer_llm)

    async def run(question: str) -> AsyncIterator[PipelineEvent]:
        started = time.perf_counter()
        usage = UsageMetadataCallbackHandler()  # counts every model call, in every node
        state = initial_state(question)
        # "updates": each node's changes as it finishes. "messages": LLM tokens as they stream.
        mode: str
        payload: Any  # multi-mode stream items are (mode, payload) tuples, loosely typed upstream
        async for mode, payload in graph.astream(
            state, stream_mode=["updates", "messages"], config={"callbacks": [usage]}
        ):
            if mode == "messages":
                chunk, meta = payload
                if meta["langgraph_node"] == "generate" and chunk.text:  # not grader JSON
                    yield TokenEvent(text=chunk.text)
                continue
            for node, update in payload.items():
                state.update(update)
                yield StepEvent(name=node, detail=_detail(node, state))
                if node == "retrieve":
                    yield ContextEvent(chunks=state["chunks"])
                elif node == "check_grounding" and route_after_grounding(state) == "generate":
                    # The streamed answer failed the check: the client should clear it.
                    yield StepEvent(name="generate", detail="regenerating")
                elif node == "refuse":
                    yield TokenEvent(text=REFUSAL)

        totals = {"input_tokens": 0, "output_tokens": 0}
        for model_usage in usage.usage_metadata.values():
            totals["input_tokens"] += model_usage["input_tokens"]
            totals["output_tokens"] += model_usage["output_tokens"]
        # Citations number the relevant chunks: those are what the answer model saw.
        async for event in finish(state["answer"], state["relevant"], started, totals):
            yield event

    return run
