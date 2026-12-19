import shutil
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app.core.config import settings
from app.core.logger import logger
from app.rag.ingestion.loader import pdf_loader
from app.rag.ingestion.splitter import document_splitter
from app.rag.vectorstores.chroma import vector_store
from app.schemas.upload import ChunkPreview, UploadResponse


class UploadService:
    def __init__(self):
        self.folder = Path(settings.DATA_DIRECTORY)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _save(self, file: UploadFile) -> Path:
        path = self.folder / Path(file.filename).name  # drops any folder parts
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        return path

    async def save_pdf(self, file: UploadFile) -> UploadResponse:
        path = self._save(file)
        pages = pdf_loader.load(str(path))
        chunks = document_splitter.split_documents(pages)

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No readable text found. Scanned PDFs are not supported.",
            )

        # Uploading the same file again replaces its old chunks.
        vector_store.delete_source(path.name)
        vector_store.add_documents(chunks)
        logger.info("Indexed %s: %d pages, %d chunks", path.name, len(pages), len(chunks))

        return UploadResponse(
            filename=path.name,
            path=str(path),
            status="uploaded",
            pages=len(pages),
            chunks=len(chunks),
            preview=[
                ChunkPreview(page_content=c.page_content[:250], metadata=c.metadata)
                for c in chunks[:3]
            ],
        )


upload_service = UploadService()