from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(min_length=1, max_length=128)
    manual: str | None = None


class SourcePassage(BaseModel):
    reference: int
    manual: str
    page_label: str | None = None
    pdf_page: int | None = None
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[SourcePassage] = Field(default_factory=list)
