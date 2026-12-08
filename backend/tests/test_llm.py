import pytest
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, SecretStr

from app.config import Settings
from app.llm import get_chat_model, get_embeddings
from app.llm_fake import FAKE_ANSWER, FakeChat, ScriptedChat


class Grade(BaseModel):  # throwaway schema, stands in for the real ones from Task 11
    relevant: list[bool]


@pytest.fixture
def fake_settings() -> Settings:
    return Settings(_env_file=None, llm_provider="fake")


@pytest.fixture
def openai_settings() -> Settings:
    # A dummy key: building the clients doesn't call the network.
    return Settings(_env_file=None, llm_provider="openai", openai_api_key=SecretStr("sk-test"))


def test_fake_provider_selected(fake_settings: Settings) -> None:
    emb = get_embeddings(fake_settings)
    assert len(emb.embed_query("x")) == 1536
    assert emb.embed_query("same text") == emb.embed_query("same text")  # deterministic
    assert isinstance(get_chat_model(fake_settings, "answer"), FakeChat)


def test_openai_provider_uses_configured_models(openai_settings: Settings) -> None:
    emb = get_embeddings(openai_settings)
    assert isinstance(emb, OpenAIEmbeddings) and emb.model == "text-embedding-3-small"

    answer = get_chat_model(openai_settings, "answer")
    fast = get_chat_model(openai_settings, "fast")
    assert isinstance(answer, ChatOpenAI) and isinstance(fast, ChatOpenAI)
    assert answer.model_name == openai_settings.answer_model
    assert fast.model_name == openai_settings.fast_model
    assert answer.temperature == 0
    assert answer.stream_usage is True  # token counts arrive with streamed answers


async def test_scripted_chat_text_and_structured() -> None:
    m = ScriptedChat(responses=["hello world", Grade(relevant=[True])])
    assert (await m.ainvoke("q")).content == "hello world"
    assert (await m.with_structured_output(Grade).ainvoke("q")).relevant == [True]


async def test_scripted_chat_streams_tokens() -> None:
    chunks = [c.content async for c in ScriptedChat(responses=["a b c"]).astream("q")]
    assert "".join(str(c) for c in chunks) == "a b c"
    # LangChain closes every stream with an empty chunk (OpenAI's carries token usage),
    # so consumers must skip empty chunks rather than emit them as tokens.
    assert [c for c in chunks if c] == ["a", " b", " c"]


async def test_scripted_chat_fails_when_script_exhausted() -> None:
    with pytest.raises(AssertionError, match="no scripted response"):
        await ScriptedChat(responses=[]).ainvoke("q")


async def test_scripted_chat_rejects_wrong_response_kind() -> None:
    with pytest.raises(AssertionError, match="expected Grade"):
        await ScriptedChat(responses=["text"]).with_structured_output(Grade).ainvoke("q")
    with pytest.raises(AssertionError, match="expected text"):
        await ScriptedChat(responses=[Grade(relevant=[])]).ainvoke("q")


async def test_scripted_chat_records_prompts() -> None:
    m = ScriptedChat(responses=["ok"])
    await m.ainvoke("what is RAG?")
    assert "what is RAG?" in m.prompts[0]


async def test_fake_chat_never_runs_out() -> None:
    m = FakeChat()
    for _ in range(3):
        assert (await m.ainvoke("q")).content == FAKE_ANSWER


async def test_fake_chat_runs_the_whole_graph() -> None:
    # LLM_PROVIDER=fake must work for the graph too (app, e2e tests, free eval smoke runs).
    from app.pipelines.graph import build_graph, initial_state
    from tests.pipelines.conftest import StaticRetriever, make_chunk

    retriever = StaticRetriever(chunks=[make_chunk(1), make_chunk(2)])
    out = await build_graph(retriever, FakeChat(), FakeChat()).ainvoke(initial_state("q"))
    assert out["answer"] == FAKE_ANSWER and not out["refused"]
