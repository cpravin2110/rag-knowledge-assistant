import os

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.core.config import settings


class Reranker:
    """
    Re-scores retrieved chunks with a cross-encoder and keeps the best ones.
    The model name comes from RERANKER_MODEL (default: bge-reranker-base).
    """

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv(
            "RERANKER_MODEL", "BAAI/bge-reranker-base"
        )
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def rerank(
        self,
        question: str,
        docs: list[Document],
        top_k: int | None = None,
    ) -> list[Document]:
        top_k = top_k or settings.RERANK_TOP_K
        if not docs:
            return []
        pairs = [(question, d.page_content) for d in docs]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]


reranker = Reranker()