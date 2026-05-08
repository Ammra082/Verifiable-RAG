"""
Verifiable RAG — Test Configuration & Fixtures
"""

import pytest
import os
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

# Use in-memory SQLite for testing
os.environ["DATABASE_URL"] = "sqlite:///./test_verifiable_rag.db"
os.environ["SECRET_KEY"] = "test-secret-key-for-testing-only"
os.environ["GROQ_API_KEY"] = "test-key"
os.environ["UPLOAD_DIR"] = "test_uploads"
os.environ["CHROMA_PERSIST_DIR"] = "test_chroma_db"

from app.db.engine import Base
from app.db.session import get_db
from app.main import app

TEST_DB_URL = "sqlite:///./test_verifiable_rag.db"

test_engine = create_engine(
    TEST_DB_URL,
    connect_args={"check_same_thread": False},
)
TestSessionLocal = sessionmaker(bind=test_engine, autocommit=False, autoflush=False)


def override_get_db():
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    """Create all tables before tests, drop after."""
    Base.metadata.create_all(bind=test_engine)
    yield
    Base.metadata.drop_all(bind=test_engine)

    # Cleanup test files
    import shutil
    for d in ["test_uploads", "test_chroma_db"]:
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)

    if os.path.exists("test_verifiable_rag.db"):
        os.remove("test_verifiable_rag.db")


@pytest.fixture(scope="function")
def db() -> Session:
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(scope="module")
def client():
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def registered_user(client):
    """Register and return user credentials."""
    resp = client.post("/api/auth/register", json={
        "email": "testuser@example.com",
        "username": "testuser",
        "password": "TestPass123",
    })
    assert resp.status_code == 201
    return {"email": "testuser@example.com", "password": "TestPass123"}


@pytest.fixture(scope="module")
def auth_token(client, registered_user):
    """Return a valid JWT token for the test user."""
    resp = client.post("/api/auth/login", json=registered_user)
    assert resp.status_code == 200
    return resp.json()["access_token"]


@pytest.fixture(scope="module")
def auth_headers(auth_token):
    return {"Authorization": f"Bearer {auth_token}"}
