"""
Verifiable RAG — Document Service
Handles document ingestion: save → extract → chunk → embed → index.
"""

import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional
from loguru import logger
from sqlalchemy.orm import Session
from fastapi import HTTPException, status, UploadFile

from app.core.config import settings
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.rag.extractor import extract_pdf
from app.rag.chunker import chunk_document
from app.rag.embedder import get_embedding_service
from app.rag.vector_store import get_vector_store


def validate_pdf_file(file: UploadFile) -> None:
    """Validate file type and size before saving."""
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files are accepted",
            )

    if file.size and file.size > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds maximum allowed size of {settings.MAX_FILE_SIZE_MB}MB",
        )


def save_uploaded_file(file: UploadFile, user_id: int) -> tuple[str, str, int]:
    """
    Save the uploaded file to the uploads directory.

    Returns:
        Tuple of (storage_path, safe_filename, file_size_bytes)
    """
    user_dir = Path(settings.UPLOAD_DIR) / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)

    # Generate unique filename to prevent collisions
    unique_id = uuid.uuid4().hex[:8]
    original_name = Path(file.filename or "document.pdf").name
    safe_name = f"{unique_id}_{original_name}"
    storage_path = user_dir / safe_name

    content = file.file.read()
    file_size = len(content)

    if file_size > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size ({file_size // 1024}KB) exceeds limit of {settings.MAX_FILE_SIZE_MB}MB",
        )

    with open(storage_path, "wb") as f:
        f.write(content)

    logger.info(f"Saved file: {safe_name} ({file_size} bytes) for user {user_id}")
    return str(storage_path), safe_name, file_size


def ingest_document(document: Document, db: Session) -> Document:
    """
    Run the full ingestion pipeline for a newly uploaded document:
    1. Extract text from PDF
    2. Chunk with provenance metadata
    3. Embed chunks
    4. Store in ChromaDB
    5. Save chunk records to database

    Args:
        document: The Document DB record (status must be PENDING)
        db: Database session

    Returns:
        Updated Document record with status and chunk count
    """
    # Mark as processing
    document.status = DocumentStatus.PROCESSING
    db.commit()

    try:
        logger.info(f"Starting ingestion for document {document.id}: {document.filename}")

        # Step 1: Extract PDF
        extracted = extract_pdf(document.storage_path)
        document.page_count = extracted.page_count

        # Step 2: Chunk
        chunk_data_list = chunk_document(
            extracted=extracted,
            user_id=document.user_id,
            document_id=document.id,
        )

        if not chunk_data_list:
            raise ValueError("No text chunks extracted from PDF — document may be empty or image-only")

        # Step 3: Embed chunks
        embedder = get_embedding_service()
        texts = [c.text for c in chunk_data_list]
        embeddings = embedder.embed_texts(texts)

        # Step 4: Store in ChromaDB
        vector_store = get_vector_store()
        chroma_ids = vector_store.add_chunks(
            user_id=document.user_id,
            chunks=chunk_data_list,
            embeddings=embeddings,
        )

        # Step 5: Persist chunk records to DB
        db_chunks = []
        for i, chunk_data in enumerate(chunk_data_list):
            db_chunk = DocumentChunk(
                document_id=document.id,
                user_id=document.user_id,
                filename=chunk_data.filename,
                page_number=chunk_data.page_number,
                chunk_index=chunk_data.chunk_index,
                section_header=chunk_data.section_header,
                text=chunk_data.text,
                char_count=chunk_data.char_count,
                chroma_id=chroma_ids[i] if i < len(chroma_ids) else None,
            )
            db_chunks.append(db_chunk)

        db.bulk_save_objects(db_chunks)

        # Update document record
        document.chunk_count = len(db_chunks)
        document.status = DocumentStatus.INDEXED
        document.indexed_at = datetime.utcnow()
        db.commit()
        db.refresh(document)

        logger.info(
            f"Document {document.id} indexed: "
            f"{document.page_count} pages, {document.chunk_count} chunks"
        )
        return document

    except Exception as e:
        logger.error(f"Document ingestion failed for {document.id}: {e}")
        document.status = DocumentStatus.FAILED
        document.error_message = str(e)[:500]
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document processing failed: {str(e)}",
        )


def delete_document(document_id: int, user_id: int, db: Session) -> None:
    """
    Delete a document and all its associated data:
    - ChromaDB chunks
    - Database chunk records
    - Uploaded file
    - Document record
    """
    document = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user_id,
    ).first()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or access denied",
        )

    # Remove from ChromaDB
    vector_store = get_vector_store()
    deleted_chunks = vector_store.delete_document_chunks(user_id, document_id)
    logger.info(f"Deleted {deleted_chunks} vector chunks for document {document_id}")

    # Delete physical file
    if document.storage_path and os.path.exists(document.storage_path):
        try:
            os.remove(document.storage_path)
        except OSError as e:
            logger.warning(f"Could not delete file {document.storage_path}: {e}")

    # Delete from DB (chunks cascade)
    db.delete(document)
    db.commit()
    logger.info(f"Document {document_id} deleted by user {user_id}")
