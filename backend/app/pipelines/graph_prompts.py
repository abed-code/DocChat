"""Prompts for the graph's helper steps (the answer itself reuses prompts.ANSWER_PROMPT)."""

from langchain_core.prompts import ChatPromptTemplate

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You judge whether search results can help answer a question. For each numbered "
            "source, in order, answer true if it contains information that helps answer the "
            "question, false otherwise. Be strict: on-topic but not useful is false.",
        ),
        ("human", "Question: {question}\n\nSources:\n\n{context}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write search queries for a document search engine that combines keyword and "
            "semantic search. The previous query found too few useful passages. Write one "
            "different query from a new angle: use likely technical terms, synonyms or the "
            "specific names the documents would use. Return only the query.",
        ),
        ("human", "Question: {question}\nPrevious query: {query}"),
    ]
)

GROUNDING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check answers for hallucinations. grounded is true only if every claim in the "
            "answer is supported by the numbered sources. Citation markers like [1] are fine. "
            "In reason, name the first unsupported claim, or say 'all supported'.",
        ),
        ("human", "Sources:\n\n{context}\n\nAnswer: {answer}"),
    ]
)
