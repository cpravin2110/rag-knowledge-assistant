from langchain_core.documents import Document

from app.core.config import settings
from app.rag.retrieval.bm25 import bm25_retriever
from app.rag.vectorstores.chroma import vector_store


def _key(doc: Document) -> str:
    m = doc.metadata
    return f"{m.get('source')}|{m.get('page')}|{doc.page_content[:80]}"


def reciprocal_rank_fusion(result_lists, rrf_k: int = 60) -> list[Document]:
    """
    Merge several ranked lists. A chunk ranked high in any list scores high.
    Duplicates are merged because they share the same key.
    """
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            k = _key(doc)
            docs[k] = doc
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + rank + 1)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [docs[k] for k in ordered]


class HybridRetriever:
    def retrieve(self, question: str, k: int | None = None) -> list[Document]:
        k = k or settings.TOP_K
        dense = vector_store.similarity_search(question, k=k)
        sparse = bm25_retriever.search(question, k=k)
        return reciprocal_rank_fusion([dense, sparse])[:k]


hybrid_retriever = HybridRetriever()