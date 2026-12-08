"""Pipeline B: corrective RAG as a LangGraph state machine.

retrieve -> grade_chunks -> generate -> check_grounding, with two loops:
too few relevant chunks -> rewrite_query and search again (once), and an ungrounded answer ->
generate again (once). When a loop runs out, refuse instead of guessing.
"""

from typing import Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from app.pipelines.baseline import is_refusal, stream_answer
from app.pipelines.graph_prompts import GRADE_PROMPT, GROUNDING_PROMPT, REWRITE_PROMPT
from app.pipelines.prompts import format_context
from app.pipelines.schemas import REFUSAL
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
    if len(state["relevant"]) >= MIN_RELEVANT:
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
        # shortcut: token usage is dropped here; Task 12 collects it for the eval's $/query.
        usage = {"input_tokens": 0, "output_tokens": 0}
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
