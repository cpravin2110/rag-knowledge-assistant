from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"


class Source(BaseModel):
    id: int
    file: str | None = None
    page: int | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    standalone_question: str
    session_id: str