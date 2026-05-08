"""
Verifiable RAG — Retrieval Pipeline Unit Tests
Tests: BM25 retriever, RRF fusion, chunker, extractor basics
"""

import pytest
from app.rag.bm25_retriever import BM25Retriever, build_bm25_retriever
from app.rag.chunker import DocumentChunkData, _split_into_sentences
from app.rag.generator import _parse_citations_block
from app.rag.evaluator import ConfidenceResult
from app.rag.retriever import _reciprocal_rank_fusion


class TestBM25Retriever:
    @pytest.fixture
    def corpus(self):
        return [
            {
                "chroma_id": "doc1_p1_c0",
                "text": "Machine learning is a subset of artificial intelligence.",
                "metadata": {"document_id": "1", "page_number": 1},
            },
            {
                "chroma_id": "doc1_p1_c1",
                "text": "Deep learning uses neural networks with many layers.",
                "metadata": {"document_id": "1", "page_number": 1},
            },
            {
                "chroma_id": "doc1_p2_c0",
                "text": "Natural language processing enables computers to understand text.",
                "metadata": {"document_id": "1", "page_number": 2},
            },
        ]

    def test_bm25_returns_relevant_results(self, corpus):
        retriever = build_bm25_retriever(corpus)
        results = retriever.search("machine learning artificial intelligence")
        assert len(results) > 0
        # First result should be the most relevant chunk
        assert "machine learning" in results[0]["text"].lower()

    def test_bm25_empty_corpus(self):
        retriever = build_bm25_retriever([])
        results = retriever.search("any query")
        assert results == []

    def test_bm25_no_matching_results(self, corpus):
        retriever = build_bm25_retriever(corpus)
        results = retriever.search("xyzabc123 nonexistent")
        assert results == []

    def test_bm25_respects_top_k(self, corpus):
        retriever = build_bm25_retriever(corpus)
        results = retriever.search("learning", top_k=1)
        assert len(results) <= 1


class TestRRFFusion:
    def test_rrf_combines_both_lists(self):
        vector_hits = [
            {"chroma_id": "chunk_a", "score": 0.9},
            {"chroma_id": "chunk_b", "score": 0.7},
        ]
        bm25_hits = [
            {"chroma_id": "chunk_b", "chroma_id": "chunk_b", "bm25_score": 5.0},
            {"chroma_id": "chunk_c", "bm25_score": 3.0},
        ]
        # Fix: use proper list
        bm25_hits = [
            {"chroma_id": "chunk_b", "bm25_score": 5.0},
            {"chroma_id": "chunk_c", "bm25_score": 3.0},
        ]
        fused = _reciprocal_rank_fusion(vector_hits, bm25_hits)
        ids = [item[0] for item in fused]
        # chunk_b appears in both lists — should score highest
        assert "chunk_b" in ids
        assert ids[0] == "chunk_b"

    def test_rrf_empty_inputs(self):
        result = _reciprocal_rank_fusion([], [])
        assert result == []

    def test_rrf_only_vector(self):
        vector_hits = [{"chroma_id": "a"}, {"chroma_id": "b"}]
        result = _reciprocal_rank_fusion(vector_hits, [])
        assert len(result) == 2

    def test_rrf_scores_descending(self):
        vector_hits = [{"chroma_id": f"c{i}"} for i in range(5)]
        bm25_hits = [{"chroma_id": f"c{i}"} for i in range(5)]
        fused = _reciprocal_rank_fusion(vector_hits, bm25_hits)
        scores = [s for _, s in fused]
        assert scores == sorted(scores, reverse=True)


class TestChunker:
    def test_sentence_splitter_basic(self):
        text = "First sentence. Second sentence. Third one here."
        sentences = _split_into_sentences(text)
        assert len(sentences) >= 1
        assert any("First" in s for s in sentences)

    def test_chunk_data_citation_format(self):
        chunk = DocumentChunkData(
            user_id=1,
            document_id=1,
            filename="report.pdf",
            page_number=3,
            chunk_index=5,
            section_header="Introduction",
            text="Sample text here.",
            char_count=17,
        )
        citation = chunk.to_citation()
        assert "report.pdf" in citation
        assert "Page 3" in citation
        assert "Chunk 5" in citation

    def test_chunk_data_chroma_metadata(self):
        chunk = DocumentChunkData(
            user_id=2,
            document_id=10,
            filename="doc.pdf",
            page_number=1,
            chunk_index=0,
            section_header=None,
            text="Some content.",
            char_count=13,
        )
        meta = chunk.to_chroma_metadata()
        assert meta["user_id"] == "2"
        assert meta["document_id"] == "10"
        assert meta["filename"] == "doc.pdf"
        assert meta["section_header"] == ""


class TestCitationParsing:
    def test_parse_citations_block_no_citations(self):
        from app.rag.retriever import RetrievedChunk
        raw = "This is an answer.\n---CITATIONS---\n(none)"
        answer, citations = _parse_citations_block(raw, [])
        assert answer == "This is an answer."
        assert citations == []

    def test_parse_missing_citations_block(self):
        raw = "Answer without citations block."
        answer, citations = _parse_citations_block(raw, [])
        assert answer == raw
        assert citations == []
