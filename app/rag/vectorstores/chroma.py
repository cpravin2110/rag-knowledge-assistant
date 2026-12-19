from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core.config import settings
from app.rag.embeddings.huggingface_embeddings import embedding_service

# Keep this name: data already stored in Chroma uses it.
COLLECTION = "enterprise_documents"


class ChromaVectorStore:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=COLLECTION,
            embedding_function=embedding_service.model,
            persist_directory=settings.CHROMA_DB_PATH,
        )

    def add_documents(self, documents: list[Document]) -> None:
        if documents:
            self.vector_store.add_documents(documents)

    def delete_source(self, source: str) -> None:
        """Remove every chunk of one file, so re-uploads don't create duplicates."""
        self.vector_store._collection.delete(where={"source": source})

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        return self.vector_store.similarity_search(query, k=k)


vector_store = ChromaVectorStore()