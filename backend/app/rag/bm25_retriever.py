"""
Verifiable RAG — BM25 Retriever
On-demand BM25 index built from the user's document chunks.
"""

from typing import Optional
from loguru import logger


class BM25Retriever:
    """
    BM25-based keyword retriever built over a corpus of document chunks.
    Built fresh for each query to avoid stale indexes.
    """

    def __init__(self, corpus_chunks: list[dict]):
        """
        Args:
            corpus_chunks: List of dicts with 'text', 'metadata', 'chroma_id'
        """
        self.corpus_chunks = corpus_chunks
        self._bm25 = None
        self._tokenized_corpus = None

        if corpus_chunks:
            self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + lowercase tokenization."""
        import re
        text = text.lower()
        tokens = re.findall(r"\b[a-z0-9]+\b", text)
        return tokens

    def _build_index(self) -> None:
        """Build the BM25 index from the corpus."""
        from rank_bm25 import BM25Okapi

        self._tokenized_corpus = [
            self._tokenize(chunk["text"]) for chunk in self.corpus_chunks
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        logger.debug(f"BM25 index built with {len(self.corpus_chunks)} documents")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Search the BM25 index for the given query.

        Returns:
            List of result dicts with chunk data + bm25_score
        """
        if not self._bm25 or not self.corpus_chunks:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Pair each chunk with its BM25 score
        scored = [
            {**self.corpus_chunks[i], "bm25_score": float(scores[i])}
            for i in range(len(self.corpus_chunks))
            if scores[i] > 0
        ]

        # Sort descending and return top_k
        scored.sort(key=lambda x: x["bm25_score"], reverse=True)
        return scored[:top_k]


def build_bm25_retriever(corpus_chunks: list[dict]) -> BM25Retriever:
    """Build a BM25 retriever from a corpus of chunk dicts."""
    return BM25Retriever(corpus_chunks=corpus_chunks)
