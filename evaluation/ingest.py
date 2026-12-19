from pathlib import Path

from app.rag.ingestion.loader import pdf_loader
from app.rag.ingestion.splitter import document_splitter
from app.rag.vectorstores.chroma import vector_store

for pdf in sorted(Path("evaluation/docs").glob("*.pdf")):
    docs = pdf_loader.load(str(pdf))
    chunks = document_splitter.split_documents(docs)
    vector_store.add_documents(chunks)
    print(pdf.name, len(docs), "pages,", len(chunks), "chunks")