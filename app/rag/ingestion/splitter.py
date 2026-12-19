from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings


class DocumentSplitter:
    def __init__(self):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

    def split_documents(self, docs: list[Document]) -> list[Document]:
        return self._splitter.split_documents(docs)


document_splitter = DocumentSplitter()