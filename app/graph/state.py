from typing import TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    question: str
    history: list[dict]  # [{"role": "user" or "assistant", "content": "..."}]
    standalone_question: str
    docs: list[Document]
    answer: str
    sources: list[dict]