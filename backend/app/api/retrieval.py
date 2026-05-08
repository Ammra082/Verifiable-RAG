"""
Verifiable RAG — Retrieval Debug API
GET /api/retrieval/debug — Inspect what chunks would be retrieved for a query
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.auth.dependencies import get_current_user
from app.models.user import User
from app.schemas.chat import RetrievalDebugResponse, RetrievedChunk as RetrievedChunkSchema, ChatRequest
from app.rag.retriever import hybrid_retrieve

router = APIRouter(prefix="/api/retrieval", tags=["Retrieval Debug"])


@router.post("/debug", response_model=RetrievalDebugResponse)
def debug_retrieval(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> RetrievalDebugResponse:
    """
    Developer/debug endpoint: run hybrid retrieval and return raw chunk results
    without generating an answer. Useful for tuning retrieval parameters.
    """
    if not request.document_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one document ID is required",
        )

    # Validate document ownership
    from app.models.document import Document
    owned_docs = db.query(Document).filter(
        Document.id.in_(request.document_ids),
        Document.user_id == current_user.id,
    ).all()

    if len(owned_docs) != len(request.document_ids):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="One or more documents not found or access denied",
        )

    chunks, debug_info = hybrid_retrieve(
        query=request.question,
        user_id=current_user.id,
        document_ids=request.document_ids,
    )

    chunk_schemas = [
        RetrievedChunkSchema(
            chunk_id=i,
            document_id=c.document_id,
            filename=c.filename,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            section_header=c.section_header,
            text=c.text,
            score=c.rrf_score,
        )
        for i, c in enumerate(chunks)
    ]

    return RetrievalDebugResponse(
        question=request.question,
        document_ids=request.document_ids,
        retrieved_chunks=chunk_schemas,
        bm25_hits=debug_info["bm25_hits"],
        vector_hits=debug_info["vector_hits"],
        total_chunks_searched=debug_info["total_corpus_chunks"],
    )
