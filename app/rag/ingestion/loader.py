from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document


class PDFLoader:
    """Reads a PDF into one Document per page, with clean source/page metadata."""

    def load(self, path: str) -> list[Document]:
        name = Path(path).name
        pages = PyMuPDFLoader(path).load()
        docs = []
        for i, page in enumerate(pages):
            if not page.page_content.strip():
                continue  # skip empty pages (scanned images have no text)
            number = int(page.metadata.get("page", i)) + 1
            docs.append(
                Document(
                    page_content=page.page_content,
                    metadata={"source": name, "page": number},
                )
            )
        return docs


pdf_loader = PDFLoader()