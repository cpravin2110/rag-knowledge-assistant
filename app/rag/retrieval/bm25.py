import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.rag.vectorstores.chroma import vector_store


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """
    Keyword search over all chunks stored in Chroma.
    The index is rebuilt automatically when new chunks are uploaded.
    """

    def __init__(self):
        self._bm25 = None
        self._docs: list[Document] = []
        self._count = -1

    def _build(self):
        store = vector_store.vector_store
        count = store._collection.count()
        if count == self._count:
            return
        data = store.get(include=["documents", "metadatas"])
        self._docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data["documents"], data["metadatas"])
        ]
        tokenized = [_tokenize(d.page_content) for d in self._docs]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._count = count

    def search(self, query: str, k: int = 10) -> list[Document]:
        self._build()
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self._docs[i] for i in top if scores[i] > 0]


bm25_retriever = BM25Retriever()