from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ChunkSchema(BaseModel):
    id: int
    text: str
    page: int | None = None
    image_zone: str | None = None


class IngestResponse(BaseModel):
    source_id: str
    space_id: str
    version: int
    status: Literal["AVAILABLE", "ERROR"]
    page_count: int
    chunk_count: int
    text_extracted_chars: int
    title: str | None = None


class SearchResult(BaseModel):
    chunk_id: int
    source_id: str
    space_id: str
    version: int
    title: str | None
    page: int | None
    text: str
    score: float


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    space_ids: list[str] = Field(min_length=1)
    source_ids: list[str] | None = None
    limit: int = Field(default=5, ge=1, le=20)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    space_ids: list[str] = Field(min_length=1)
    source_ids: list[str] | None = None
    conversation_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    # Langue imposée pour la réponse (envoyée par le backend quand l'utilisateur en choisit une),
    # ex. language="en", language_name="English". Absente : on répond dans la langue de la question.
    language: str | None = Field(default=None, max_length=8)
    language_name: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z \-]{1,39}$")
    # Modèle de réponse choisi par l'administrateur. Absent : LLM_MODEL. L'indexation n'en dépend pas.
    model: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9.\-]{1,63}$")


class Citation(BaseModel):
    chunk_id: int
    source_id: str
    space_id: str
    version: int
    title: str | None
    page: int | None
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_evidence: bool
    model: str
    retrieved_chunks: int
    conversation_id: str | None = None
    generated_at: datetime