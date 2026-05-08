"""
Verifiable RAG — Database Engine
SQLAlchemy synchronous engine configuration.
Swap DATABASE_URL to PostgreSQL URL to switch databases.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase
from app.core.config import settings

# Connect args only needed for SQLite
connect_args = {}
if settings.DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    echo=settings.DEBUG,
)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
    pass
