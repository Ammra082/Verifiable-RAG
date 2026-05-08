"""
Verifiable RAG — Database Initialization
Creates all tables on startup and runs SQLite column migrations safely.
Safe to call multiple times — idempotent.
"""

import os
from loguru import logger
from sqlalchemy import text
from app.db.engine import engine, Base
from app.core.config import settings

# Import all models so SQLAlchemy can discover them
from app.models import user, document, chat  # noqa: F401
from app.models.chat import QueryAnalytics  # noqa: F401


# ── Column migrations ──────────────────────────────────────────
# SQLite does NOT auto-add columns to existing tables.
# Each entry: (table_name, column_name, column_definition)
COLUMN_MIGRATIONS = [
    # New faithfulness + mode columns added to chat_messages
    ("chat_messages", "faithfulness_score",  "REAL"),
    ("chat_messages", "faithfulness_label",  "VARCHAR(30)"),
    ("chat_messages", "faithfulness_reason", "TEXT"),
    ("chat_messages", "chat_mode",           "VARCHAR(20) DEFAULT 'rag'"),
    ("chat_messages", "web_citations",       "TEXT"),
]


def _get_existing_columns(conn, table: str) -> set:
    """Return the set of column names already in a SQLite table."""
    rows = conn.execute(text("PRAGMA table_info({})".format(table))).fetchall()
    return {row[1] for row in rows}  # row[1] is the column name


def _run_column_migrations(conn) -> None:
    """Add any missing columns to existing tables (ALTER TABLE ADD COLUMN)."""
    for table, column, col_def in COLUMN_MIGRATIONS:
        try:
            existing = _get_existing_columns(conn, table)
            if column not in existing:
                sql = "ALTER TABLE {} ADD COLUMN {} {}".format(table, column, col_def)
                conn.execute(text(sql))
                logger.info("Migration: added column {}.{}".format(table, column))
            # else: column already exists — skip silently
        except Exception as e:
            logger.warning("Migration warning ({}.{}): {}".format(table, column, e))


def init_db() -> None:
    """Create database tables, run column migrations, and create required directories."""
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    with engine.begin() as conn:
        # 1. Create any brand-new tables (safe if they already exist)
        Base.metadata.create_all(bind=engine)

        # 2. Add any missing columns to existing tables
        _run_column_migrations(conn)

    logger.info("Database tables created / verified.")
