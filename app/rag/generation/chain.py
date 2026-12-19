from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import settings
from app.core.prompts import RAG_PROMPT


def _text(content) -> str:
    """Gemini can return a list of blocks. This pulls out just the text."""
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "")
        for b in content
        if isinstance(b, dict) and b.get("type") == "text"
    )


class AnswerGenerator:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.MODEL_NAME,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0,
        )
        self.prompt = ChatPromptTemplate.from_template(RAG_PROMPT)

    def generate(self, question: str, docs: list[Document]) -> dict:
        if not docs:
            return {"answer": "Not found in the documents.", "sources": []}

        context = "\n\n".join(
            f"[{i}] ({d.metadata.get('source')}, p.{d.metadata.get('page')})\n{d.page_content}"
            for i, d in enumerate(docs, 1)
        )
        resp = (self.prompt | self.llm).invoke(
            {"context": context, "question": question}
        )
        sources = [
            {
                "id": i,
                "file": d.metadata.get("source"),
                "page": d.metadata.get("page"),
            }
            for i, d in enumerate(docs, 1)
        ]
        return {"answer": _text(resp.content), "sources": sources}


answer_generator = AnswerGenerator()