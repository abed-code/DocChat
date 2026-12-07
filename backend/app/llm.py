"""The single place that decides which embedding and chat models the app uses."""

from typing import Literal

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import Settings
from app.db.models import EMBEDDING_DIM
from app.llm_fake import FakeChat


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.llm_provider == "fake":
        # Same text -> same vector, so tests are repeatable.
        return DeterministicFakeEmbedding(size=EMBEDDING_DIM)
    return OpenAIEmbeddings(model=settings.embedding_model, openai_api_key=settings.openai_api_key)


def get_chat_model(settings: Settings, role: Literal["fast", "answer"]) -> BaseChatModel:
    """`fast`: cheap model for rewrite/grade/grounding checks. `answer`: writes the answer."""
    if settings.llm_provider == "fake":
        return FakeChat()
    return ChatOpenAI(
        model=settings.answer_model if role == "answer" else settings.fast_model,
        temperature=0,  # as repeatable as possible, for the eval
        stream_usage=True,  # include token counts when streaming, for cost tracking
        api_key=settings.openai_api_key,
    )
