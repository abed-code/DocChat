from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from app.pipelines.baseline import make_baseline
from app.pipelines.graph import make_graph
from app.pipelines.schemas import Pipeline

PipelineName = Literal["baseline", "graph"]


def build_pipeline(
    name: PipelineName,
    *,
    retriever: BaseRetriever,
    answer_llm: BaseChatModel,
    fast_llm: BaseChatModel,
) -> Pipeline:
    """The one place that maps a pipeline name to its implementation (API and eval share it)."""
    if name == "baseline":
        return make_baseline(retriever, answer_llm)
    return make_graph(retriever, fast_llm, answer_llm)
