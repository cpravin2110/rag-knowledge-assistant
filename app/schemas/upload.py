from typing import Any

from pydantic import BaseModel


class ChunkPreview(BaseModel):
    page_content: str
    metadata: dict[str, Any]


class UploadResponse(BaseModel):
    filename: str
    path: str
    status: str
    pages: int
    chunks: int
    preview: list[ChunkPreview]