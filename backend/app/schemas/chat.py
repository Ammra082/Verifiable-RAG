"""
Verifiable RAG — Chat Schemas (Pydantic v2)
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class Citation(BaseModel):
    doc_filename: str
    page_number: int
    chunk_index: int
    text_snippet: str
    document_id: int


class RetrievedChunk(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    page_number: int
    chunk_index: int
    section_header: Optional[str] = None
    text: str
    score: float


class ConfidenceEvaluation(BaseModel):
    confidence_score: float
    confidence_label: str
    confidence_reason: str


class FaithfulnessEvaluation(BaseModel):
    faithfulness_score: float       # 0-100, -1 if unavailable
    faithfulness_label: str         # Faithful | Mostly Faithful | Partial | etc.
    faithfulness_reason: str


class ChatRequest(BaseModel):
    question: str
    document_ids: list[int]
    session_id: Optional[int] = None

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What are the main findings in section 3?",
                "document_ids": [1, 2],
                "session_id": None,
            }
        }


class ChatResponse(BaseModel):
    session_id: int
    message_id: int
    question: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    confidence: ConfidenceEvaluation
    faithfulness: Optional[FaithfulnessEvaluation] = None
    sources_found: int


class ChatMessageResponse(BaseModel):
    id: int
    role: str
    content: str
    citations: Optional[list[Citation]] = None
    confidence_score: Optional[float] = None
    confidence_label: Optional[str] = None
    confidence_reason: Optional[str] = None
    faithfulness_score: Optional[float] = None
    faithfulness_label: Optional[str] = None
    faithfulness_reason: Optional[str] = None
    chat_mode: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ChatSessionResponse(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0

    model_config = {"from_attributes": True}


class RetrievalDebugResponse(BaseModel):
    question: str
    document_ids: list[int]
    retrieved_chunks: list[RetrievedChunk]
    bm25_hits: int
    vector_hits: int
    total_chunks_searched: int

