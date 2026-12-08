"""Chat models that never call a network: used by tests and by LLM_PROVIDER=fake."""

from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, get_buffer_string
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field

FAKE_ANSWER = "Fake answer citing the first source [1]."


class ScriptedChat(BaseChatModel):
    """Replies with the next item of `responses` on every call.

    A `str` item answers a normal (or streamed) call; a pydantic item answers a
    `.with_structured_output(Schema)` call. Calling more times than scripted, or
    getting the wrong kind of item, fails the test loudly.
    """

    responses: list[Any] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)  # every prompt received, for assertions
    # Token counts reported at the end of each streamed reply, like OpenAI's stream_usage.
    usage: dict[str, int] | None = None
    model_name: str = "scripted"  # reported with usage, as OpenAI does; usage callbacks key on it

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _next(self, messages: list[BaseMessage]) -> Any:
        self.prompts.append(get_buffer_string(messages))
        assert self.responses, "no scripted response left: the code made an unexpected LLM call"
        return self.responses.pop(0)

    def _next_text(self, messages: list[BaseMessage]) -> str:
        reply = self._next(messages)
        assert isinstance(reply, str), f"expected text, got {type(reply).__name__}"
        return reply

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        message = AIMessage(content=self._next_text(messages))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        # Word by word, like a real model streaming tokens.
        for i, word in enumerate(self._next_text(messages).split(" ")):
            text = word if i == 0 else f" {word}"
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk
        if self.usage:
            usage = UsageMetadata(
                input_tokens=self.usage["input_tokens"],
                output_tokens=self.usage["output_tokens"],
                total_tokens=self.usage["input_tokens"] + self.usage["output_tokens"],
            )
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    usage_metadata=usage,
                    response_metadata={"model_name": self.model_name},
                )
            )

    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, Any]:
        assert isinstance(schema, type), "ScriptedChat supports pydantic schemas only"

        def respond(value: LanguageModelInput) -> Any:
            reply = self._next(self._convert_input(value).to_messages())
            assert isinstance(reply, schema), (
                f"expected {schema.__name__}, got {type(reply).__name__}"
            )
            return reply

        return RunnableLambda(respond)


class FakeChat(ScriptedChat):
    """Never runs out: the stand-in model for the whole app under LLM_PROVIDER=fake."""

    def _next(self, messages: list[BaseMessage]) -> Any:
        self.prompts.append(get_buffer_string(messages))
        return FAKE_ANSWER

    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, BaseModel]:
        # Imported here: the graph module imports pipeline code that this module shouldn't load.
        from app.pipelines.graph import GradeOut, GroundingOut, RewriteOut

        canned: dict[Any, BaseModel] = {
            GradeOut: GradeOut(relevant=[True] * 50),  # extra verdicts are ignored by the grader
            RewriteOut: RewriteOut(query="fake rewritten query"),
            GroundingOut: GroundingOut(grounded=True, reason="fake: always grounded"),
        }
        if schema not in canned:
            raise NotImplementedError(f"FakeChat has no canned reply for {schema!r}")
        reply = canned[schema]
        return RunnableLambda(lambda _: reply)
