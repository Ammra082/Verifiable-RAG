"""
Verifiable RAG — Chat Service
Orchestrates the full RAG pipeline: retrieve → generate → evaluate → persist.
"""

import json
import time
from datetime import datetime
from loguru import logger
from sqlalchemy.orm import Session

from app.models.chat import ChatSession, ChatMessage, EvaluationLog, QueryAnalytics
from app.models.document import Document
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    Citation as CitationSchema,
    RetrievedChunk as RetrievedChunkSchema,
    ConfidenceEvaluation,
    FaithfulnessEvaluation,
)
from app.rag.retriever import hybrid_retrieve
from app.rag.generator import generate_answer
from app.rag.evaluator import evaluate_confidence
from app.services.faithfulness import score_faithfulness


def _validate_document_access(
    document_ids: list[int], user_id: int, db: Session
) -> list[int]:
    """
    Verify the user owns all requested documents and they are indexed.
    Returns the validated list of document IDs.
    Raises ValueError if any document is inaccessible.
    """
    accessible_docs = db.query(Document).filter(
        Document.id.in_(document_ids),
        Document.user_id == user_id,
    ).all()

    accessible_ids = {d.id for d in accessible_docs}
    requested_ids = set(document_ids)

    if inaccessible := requested_ids - accessible_ids:
        raise ValueError(
            f"Documents not found or access denied: {list(inaccessible)}"
        )

    not_indexed = [d for d in accessible_docs if d.status.value != "indexed"]
    if not_indexed:
        names = [d.filename for d in not_indexed]
        raise ValueError(
            f"Documents not yet indexed (still processing): {names}"
        )

    return list(accessible_ids)


def _get_or_create_session(
    session_id: int | None, user_id: int, document_ids: list[int], db: Session
) -> ChatSession:
    """Get existing chat session or create a new one."""
    if session_id:
        session = db.query(ChatSession).filter(
            ChatSession.id == session_id,
            ChatSession.user_id == user_id,
        ).first()
        if session:
            return session

    session = ChatSession(
        user_id=user_id,
        title="New Chat",
        document_ids=json.dumps(document_ids),
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def process_chat(
    request: ChatRequest,
    user_id: int,
    db: Session,
) -> ChatResponse:
    """
    Execute the full Verifiable RAG pipeline for a chat request:
    1. Validate document access
    2. Hybrid retrieval (BM25 + vector + RRF)
    3. Grounded answer generation
    4. Confidence evaluation
    5. Persist messages and evaluation log
    6. Return structured response with citations and confidence

    Args:
        request: ChatRequest with question, document_ids, and optional session_id
        user_id: Authenticated user's ID
        db: Database session

    Returns:
        ChatResponse with answer, citations, chunks, and confidence evaluation
    """
    # Step 1: Validate document access
    try:
        validated_doc_ids = _validate_document_access(
            request.document_ids, user_id, db
        )
    except ValueError as e:
        raise ValueError(str(e))

    # Step 2: Hybrid retrieval
    logger.info(
        f"Chat: user={user_id}, docs={validated_doc_ids}, "
        f"question='{request.question[:80]}'"
    )
    retrieved_chunks, debug_info = hybrid_retrieve(
        query=request.question,
        user_id=user_id,
        document_ids=validated_doc_ids,
    )

    logger.info(
        f"Retrieved {len(retrieved_chunks)} chunks "
        f"(vector={debug_info['vector_hits']}, bm25={debug_info['bm25_hits']})"
    )

    # Step 3: Generate grounded answer
    generated = generate_answer(
        question=request.question,
        chunks=retrieved_chunks,
    )

    # Step 4: Confidence evaluation + faithfulness scoring (parallel-ish)
    t0 = time.time()
    confidence = evaluate_confidence(
        question=request.question,
        answer=generated,
        chunks=retrieved_chunks,
    )
    faithfulness = score_faithfulness(
        question=request.question,
        answer=generated.answer_text,
        chunks=retrieved_chunks,
    )
    elapsed_ms = int((time.time() - t0) * 1000)

    # Step 5: Get or create session
    session = _get_or_create_session(
        session_id=request.session_id,
        user_id=user_id,
        document_ids=validated_doc_ids,
        db=db,
    )

    # Persist user message
    citations_json = json.dumps([
        {
            "doc_filename": c.doc_filename,
            "page_number": c.page_number,
            "chunk_index": c.chunk_index,
            "text_snippet": c.text_snippet,
            "document_id": c.document_id,
        }
        for c in generated.citations
    ])

    chunks_json = json.dumps([
        {
            "chroma_id": c.chroma_id,
            "text": c.text[:500],
            "filename": c.filename,
            "page_number": c.page_number,
            "chunk_index": c.chunk_index,
            "document_id": c.document_id,
            "rrf_score": c.rrf_score,
        }
        for c in retrieved_chunks
    ])

    user_msg = ChatMessage(
        session_id=session.id,
        user_id=user_id,
        role="user",
        content=request.question,
    )
    db.add(user_msg)

    assistant_msg = ChatMessage(
        session_id=session.id,
        user_id=user_id,
        role="assistant",
        content=generated.answer_text,
        citations=citations_json,
        retrieved_chunks=chunks_json,
        confidence_score=confidence.confidence_score,
        confidence_label=confidence.confidence_label,
        confidence_reason=confidence.confidence_reason,
        faithfulness_score=faithfulness.get("score"),
        faithfulness_label=faithfulness.get("label"),
        faithfulness_reason=faithfulness.get("reason"),
        chat_mode="rag",
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    # Track analytics
    analytics = QueryAnalytics(
        user_id=user_id,
        question=request.question[:200],
        mode="rag",
        confidence_score=confidence.confidence_score,
        confidence_label=confidence.confidence_label,
        faithfulness_score=faithfulness.get("score") if faithfulness.get("score", -1) >= 0 else None,
        faithfulness_label=faithfulness.get("label"),
        sources_found=len(retrieved_chunks),
        response_time_ms=elapsed_ms,
    )
    db.add(analytics)

    # Persist evaluation log
    eval_log = EvaluationLog(
        message_id=assistant_msg.id,
        user_id=user_id,
        question=request.question,
        answer=generated.answer_text,
        retrieved_chunks_json=chunks_json,
        citations_json=citations_json,
        confidence_score=confidence.confidence_score,
        confidence_label=confidence.confidence_label,
        confidence_reason=confidence.confidence_reason,
    )
    db.add(eval_log)

    # Update session title (use first question as title)
    if session.title == "New Chat":
        session.title = request.question[:60] + ("..." if len(request.question) > 60 else "")
    session.updated_at = datetime.utcnow()
    db.commit()

    # Step 6: Build response
    citation_schemas = [
        CitationSchema(
            doc_filename=c.doc_filename,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            text_snippet=c.text_snippet,
            document_id=c.document_id,
        )
        for c in generated.citations
    ]

    chunk_schemas = [
        RetrievedChunkSchema(
            chunk_id=0,  # chroma_id is the actual key
            document_id=c.document_id,
            filename=c.filename,
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            section_header=c.section_header,
            text=c.text,
            score=c.rrf_score,
        )
        for c in retrieved_chunks
    ]

    confidence_schema = ConfidenceEvaluation(
        confidence_score=confidence.confidence_score,
        confidence_label=confidence.confidence_label,
        confidence_reason=confidence.confidence_reason,
    )

    logger.info(
        f"Chat complete: session={session.id}, msg={assistant_msg.id}, "
        f"confidence={confidence.confidence_label} ({confidence.confidence_score:.1f})"
    )

    return ChatResponse(
        session_id=session.id,
        message_id=assistant_msg.id,
        question=request.question,
        answer=generated.answer_text,
        citations=citation_schemas,
        retrieved_chunks=chunk_schemas,
        confidence=confidence_schema,
        faithfulness=FaithfulnessEvaluation(
            faithfulness_score=faithfulness.get("score", -1),
            faithfulness_label=faithfulness.get("label", "Unknown"),
            faithfulness_reason=faithfulness.get("reason", ""),
        ) if faithfulness.get("score", -1) >= 0 else None,
        sources_found=len(retrieved_chunks),
    )
