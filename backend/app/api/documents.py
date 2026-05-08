"""
Verifiable RAG — Documents API Routes
POST   /api/documents/upload
GET    /api/documents/
DELETE /api/documents/{document_id}
GET    /api/documents/{document_id}/chunks
"""

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, status, BackgroundTasks
from sqlalchemy.orm import Session
from loguru import logger

from app.db.session import get_db
from app.auth.dependencies import get_current_user
from app.models.user import User
from app.models.document import Document, DocumentStatus
from app.schemas.document import (
    DocumentResponse,
    DocumentListResponse,
    ChunkResponse,
    DocumentDeleteResponse,
)
from app.services.document_service import (
    validate_pdf_file,
    save_uploaded_file,
    ingest_document,
    delete_document,
)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentResponse:
    """
    Upload a PDF document and trigger background ingestion.
    The document status will be 'pending' → 'processing' → 'indexed' (or 'failed').
    """
    validate_pdf_file(file)

    storage_path, safe_filename, file_size = save_uploaded_file(file, current_user.id)

    document = Document(
        user_id=current_user.id,
        filename=safe_filename,
        original_filename=file.filename or "document.pdf",
        storage_path=storage_path,
        file_size=file_size,
        status=DocumentStatus.PENDING,
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    logger.info(f"Document created: {document.id} ({document.original_filename}) for user {current_user.id}")

    # Run ingestion synchronously for simplicity
    # In production, use Celery/ARQ/background worker
    ingest_document(document, db)

    db.refresh(document)
    return DocumentResponse.model_validate(document)


@router.get("/", response_model=DocumentListResponse)
def list_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentListResponse:
    """List all documents belonging to the current user."""
    documents = (
        db.query(Document)
        .filter(Document.user_id == current_user.id)
        .order_by(Document.uploaded_at.desc())
        .all()
    )
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in documents],
        total=len(documents),
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentResponse:
    """Get a single document by ID (must belong to current user)."""
    document = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == current_user.id,
    ).first()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or access denied",
        )
    return DocumentResponse.model_validate(document)


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document_route(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentDeleteResponse:
    """Delete a document and all its associated chunks and vector data."""
    delete_document(document_id=document_id, user_id=current_user.id, db=db)
    return DocumentDeleteResponse(
        message="Document and all associated data deleted successfully",
        document_id=document_id,
    )


@router.get("/{document_id}/chunks", response_model=list[ChunkResponse])
def get_document_chunks(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ChunkResponse]:
    """Get all chunks for a document (for inspection/debugging)."""
    from app.models.document import DocumentChunk

    document = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == current_user.id,
    ).first()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or access denied",
        )

    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )
    return [ChunkResponse.model_validate(c) for c in chunks]
