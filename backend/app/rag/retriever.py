"""
Verifiable RAG — Hybrid Retriever
Combines BM25 keyword retrieval and vector similarity search
using Reciprocal Rank Fusion (RRF) for score merging.
"""

from dataclasses import dataclass
from typing import Optional
from loguru import logger

from app.rag.embedder import get_embedding_service
from app.rag.vector_store import get_vector_store
from app.rag.bm25_retriever import build_bm25_retriever
from app.core.config import settings


@dataclass
class RetrievedChunk:
    """A chunk retrieved by the hybrid pipeline with a fused RRF score."""
    chroma_id: str
    text: str
    filename: str
    page_number: int
    chunk_index: int
    document_id: int
    user_id: int
    section_header: Optional[str]
    rrf_score: float
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None


def _reciprocal_rank_fusion(
    vector_hits: list[dict],
    bm25_hits: list[dict],
    k: int = 60,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> list[tuple[str, float]]:
    """
    Merge two ranked lists using Reciprocal Rank Fusion.

    RRF score = Σ weight / (k + rank)

    Args:
        vector_hits: Vector search results (ranked by cosine similarity)
        bm25_hits: BM25 keyword results (ranked by BM25 score)
        k: RRF smoothing constant
        vector_weight: Weight multiplier for vector ranks
        bm25_weight: Weight multiplier for BM25 ranks

    Returns:
        List of (chroma_id, fused_score) sorted descending
    """
    scores: dict[str, float] = {}

    for rank, hit in enumerate(vector_hits):
        chroma_id = hit["chroma_id"]
        scores[chroma_id] = scores.get(chroma_id, 0.0) + vector_weight / (k + rank + 1)

    for rank, hit in enumerate(bm25_hits):
        chroma_id = hit["chroma_id"]
        scores[chroma_id] = scores.get(chroma_id, 0.0) + bm25_weight / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_retrieve(
    query: str,
    user_id: int,
    document_ids: list[int],
    top_k: Optional[int] = None,
) -> tuple[list[RetrievedChunk], dict]:
    """
    Execute the full hybrid retrieval pipeline:
    1. Embed query
    2. Vector similarity search (ChromaDB)
    3. BM25 keyword search (rank-bm25)
    4. Merge with Reciprocal Rank Fusion
    5. Return top-k diverse results

    Args:
        query: User's question
        user_id: Authenticated user's ID
        document_ids: List of document IDs to scope the search
        top_k: Number of results to return (default from config)

    Returns:
        Tuple of (ranked RetrievedChunk list, debug metadata dict)
    """
    top_k = top_k or settings.TOP_K_RETRIEVAL
    embedder = get_embedding_service()
    vector_store = get_vector_store()

    logger.info(
        f"Hybrid retrieval: user={user_id}, docs={document_ids}, query='{query[:80]}...'"
    )

    # Step 1: Embed the query
    query_embedding = embedder.embed_query(query)

    # Step 2: Vector similarity search
    vector_hits = vector_store.query(
        user_id=user_id,
        query_embedding=query_embedding,
        document_ids=document_ids,
        top_k=top_k * 2,  # over-retrieve, RRF will rerank
    )
    logger.debug(f"Vector search returned {len(vector_hits)} hits")

    # Step 3: BM25 keyword search
    corpus_chunks = vector_store.get_all_chunks_for_user(
        user_id=user_id,
        document_ids=document_ids,
    )
    bm25_retriever = build_bm25_retriever(corpus_chunks)
    bm25_hits = bm25_retriever.search(query, top_k=top_k * 2)
    logger.debug(f"BM25 search returned {len(bm25_hits)} hits")

    # Step 4: Reciprocal Rank Fusion
    fused_ranking = _reciprocal_rank_fusion(
        vector_hits=vector_hits,
        bm25_hits=bm25_hits,
        vector_weight=settings.VECTOR_WEIGHT,
        bm25_weight=settings.BM25_WEIGHT,
    )

    # Build a lookup for quick metadata access
    all_hits_by_id: dict[str, dict] = {
        h["chroma_id"]: h for h in vector_hits + bm25_hits
    }
    vector_scores: dict[str, float] = {h["chroma_id"]: h.get("score", 0.0) for h in vector_hits}
    bm25_scores: dict[str, float] = {h["chroma_id"]: h.get("bm25_score", 0.0) for h in bm25_hits}

    # Step 5: Build final result list
    results: list[RetrievedChunk] = []
    for chroma_id, rrf_score in fused_ranking[:top_k]:
        hit = all_hits_by_id.get(chroma_id)
        if not hit:
            continue

        meta = hit.get("metadata", {})
        results.append(
            RetrievedChunk(
                chroma_id=chroma_id,
                text=hit["text"],
                filename=meta.get("filename", "unknown"),
                page_number=int(meta.get("page_number", 0)),
                chunk_index=int(meta.get("chunk_index", 0)),
                document_id=int(meta.get("document_id", 0)),
                user_id=int(meta.get("user_id", user_id)),
                section_header=meta.get("section_header") or None,
                rrf_score=rrf_score,
                vector_score=vector_scores.get(chroma_id),
                bm25_score=bm25_scores.get(chroma_id),
            )
        )

    debug_info = {
        "vector_hits": len(vector_hits),
        "bm25_hits": len(bm25_hits),
        "total_corpus_chunks": len(corpus_chunks),
        "fused_candidates": len(fused_ranking),
        "returned": len(results),
    }

    logger.info(
        f"Hybrid retrieval complete: {len(results)} chunks returned "
        f"(vector={len(vector_hits)}, bm25={len(bm25_hits)})"
    )

    return results, debug_info
