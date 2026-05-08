"""
Verifiable RAG — Core Configuration
All settings are loaded from environment variables / .env file.
"""

from pydantic_settings import BaseSettings
from pydantic import field_validator
from typing import List
import json


class Settings(BaseSettings):
    # ── Application ──────────────────────────────────────────
    APP_NAME: str = "Verifiable RAG"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "development"

    # ── Security ─────────────────────────────────────────────
    SECRET_KEY: str = "dev-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # ── Database ─────────────────────────────────────────────
    DATABASE_URL: str = "sqlite:///./verifiable_rag.db"

    # ── File Storage ─────────────────────────────────────────
    UPLOAD_DIR: str = "uploads"
    MAX_FILE_SIZE_MB: int = 50

    # ── Vector Store ─────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = "chroma_db"

    # ── Embeddings ───────────────────────────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # ── LLM Provider ─────────────────────────────────────────
    LLM_PROVIDER: str = "groq"
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o"

    # ── RAG Configuration ────────────────────────────────────
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    TOP_K_RETRIEVAL: int = 6
    BM25_WEIGHT: float = 0.4
    VECTOR_WEIGHT: float = 0.6

    # ── Backend URL ───────────────────────────────────────────
    BACKEND_URL: str = "http://localhost:8000"

    # ── CORS ─────────────────────────────────────────────────
    ALLOWED_ORIGINS: List[str] = ["http://localhost:8501", "http://localhost:3000"]

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_origins(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return [v]
        return v

    @property
    def max_file_size_bytes(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    model_config = {
        "env_file": (".env", "../.env", "../../.env"),  # search CWD and parent dirs
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
