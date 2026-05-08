"""
Verifiable RAG — Embedding Service
Singleton wrapper around SentenceTransformers for efficient batch encoding.
Model is loaded once at startup and reused throughout the application lifecycle.
"""

from functools import lru_cache
from typing import Optional
import numpy as np
from loguru import logger
from app.core.config import settings


class EmbeddingService:
    """
    Lazy-loading SentenceTransformer wrapper.
    The model is only loaded when first requested, then cached.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Embedding model loaded: {self.model_name}")
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Encode a list of texts into embedding vectors.

        Args:
            texts: List of strings to embed

        Returns:
            List of embedding vectors (each is a list of floats)
        """
        if not texts:
            return []

        model = self._load_model()
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([query])[0]

    def embed_single(self, text: str) -> list[float]:
        """Embed a single piece of text."""
        return self.embed_texts([text])[0]


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return the singleton EmbeddingService instance."""
    return EmbeddingService(model_name=settings.EMBEDDING_MODEL)
