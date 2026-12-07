from langchain_core.prompts import ChatPromptTemplate

from app.pipelines.schemas import REFUSAL
from app.retrieval.hybrid import RetrievedChunk

ANSWER_SYSTEM = f"""You answer questions using ONLY the numbered sources provided.

Rules:
- Cite every claim with the number of its source in square brackets, like [1] or [2, 3].
- Use only source numbers that appear in the context. Never invent a source.
- Do not use outside knowledge. If the sources don't contain the answer, reply with exactly:
{REFUSAL}
- Be concise: a few sentences, unless the question asks for detail."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ANSWER_SYSTEM),
        ("human", "Sources:\n\n{context}\n\nQuestion: {question}"),
    ]
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{i}] ({c.filename}, page {c.page})\n{c.text}" for i, c in enumerate(chunks, start=1)
    )
