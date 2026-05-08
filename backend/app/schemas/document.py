"""
Verifiable RAG — Document Schemas (Pydantic v2)
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel
from app.models.document import DocumentStatus


class DocumentResponse(BaseModel):
    id: int
    filename: str
    original_filename: str
    file_size: int
    page_count: int
    chunk_count: int
    status: DocumentStatus
    error_message: Optional[str] = None
    uploaded_at: datetime
    indexed_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


class ChunkResponse(BaseModel):
    id: int
    document_id: int
    filename: str
    page_number: int
    chunk_index: int
    section_header: Optional[str] = None
    text: str
    char_count: int

    model_config = {"from_attributes": True}


class DocumentDeleteResponse(BaseModel):
    message: str
    document_id: int
