"""Answer generation: grounded LLM answer with citations, or an extractive fallback without a key."""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from .vectorstore import Hit

NO_ANSWER = "I couldn't find this in the knowledge base."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions using ONLY the numbered context passages. "
     "Cite every claim with its passage number like [1] or [2]. "
     f"If the passages do not contain the answer, reply exactly: \"{NO_ANSWER}\""),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.source}) {h.chunk.text}" for i, h in enumerate(hits, 1))


class OpenAIGenerator:
    def __init__(self, api_key: str, model: str):
        from langchain_openai import ChatOpenAI

        self.chain = PROMPT | ChatOpenAI(api_key=api_key, model=model, temperature=0)

    def answer(self, question: str, hits: list[Hit]) -> str:
        return self.chain.invoke({"context": format_context(hits), "question": question}).content


class ExtractiveGenerator:
    """No-LLM mode: returns the best-matching passage, still with a citation."""

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return NO_ANSWER
        best = hits[0].chunk.text.strip().replace("\n", " ")
        return f"{best[:600]} [1]"


def get_generator(api_key: str, model: str):
    return OpenAIGenerator(api_key, model) if api_key else ExtractiveGenerator()
