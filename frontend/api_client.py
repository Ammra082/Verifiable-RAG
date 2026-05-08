"""
Verifiable RAG — API Client for Streamlit Frontend
All communication with the backend REST API goes through this module.
"""

import requests
from typing import Optional
from app_config import BACKEND_URL


class APIClient:
    """HTTP client for Verifiable RAG backend API."""

    def __init__(self, token: Optional[str] = None):
        self.base_url = BACKEND_URL.rstrip("/")
        self.token = token
        self.session = requests.Session()
        if token:
            self.session.headers.update({"Authorization": f"Bearer {token}"})

    def _get(self, path: str, **kwargs) -> requests.Response:
        return self.session.get(f"{self.base_url}{path}", **kwargs)

    def _post(self, path: str, **kwargs) -> requests.Response:
        return self.session.post(f"{self.base_url}{path}", **kwargs)

    def _delete(self, path: str, **kwargs) -> requests.Response:
        return self.session.delete(f"{self.base_url}{path}", **kwargs)

    # ── Auth ─────────────────────────────────────────────────

    def register(self, email: str, username: str, password: str) -> dict:
        resp = self._post("/api/auth/register", json={
            "email": email, "username": username, "password": password
        })
        resp.raise_for_status()
        return resp.json()

    def login(self, email: str, password: str) -> dict:
        resp = self._post("/api/auth/login", json={"email": email, "password": password})
        resp.raise_for_status()
        return resp.json()

    def get_me(self) -> dict:
        resp = self._get("/api/auth/me")
        resp.raise_for_status()
        return resp.json()

    # ── Documents ─────────────────────────────────────────────

    def upload_document(self, file_bytes: bytes, filename: str) -> dict:
        resp = self._post(
            "/api/documents/upload",
            files={"file": (filename, file_bytes, "application/pdf")},
        )
        resp.raise_for_status()
        return resp.json()

    def list_documents(self) -> dict:
        resp = self._get("/api/documents/")
        resp.raise_for_status()
        return resp.json()

    def delete_document(self, document_id: int) -> dict:
        resp = self._delete(f"/api/documents/{document_id}")
        resp.raise_for_status()
        return resp.json()

    def get_document_chunks(self, document_id: int) -> list:
        resp = self._get(f"/api/documents/{document_id}/chunks")
        resp.raise_for_status()
        return resp.json()

    # ── Chat ──────────────────────────────────────────────────

    def chat(self, question: str, document_ids: list[int], session_id: Optional[int] = None) -> dict:
        resp = self._post("/api/chat/", json={
            "question": question,
            "document_ids": document_ids,
            "session_id": session_id,
        })
        resp.raise_for_status()
        return resp.json()

    def list_sessions(self) -> list:
        resp = self._get("/api/chat/sessions")
        resp.raise_for_status()
        return resp.json()

    def get_session_messages(self, session_id: int) -> list:
        resp = self._get(f"/api/chat/sessions/{session_id}/messages")
        resp.raise_for_status()
        return resp.json()

    def delete_session(self, session_id: int) -> None:
        resp = self._delete(f"/api/chat/sessions/{session_id}")
        resp.raise_for_status()

    def general_chat(self, question: str, history: list = None) -> dict:
        """
        Web-grounded chat. Returns:
          - answer: str (with [Source N] inline citations)
          - web_citations: list of {index, title, url, snippet}
          - sources_searched: int
          - mode: "web_grounded" | "web_fallback"
        """
        resp = self._post("/api/chat/general", json={
            "question": question,
            "history": history or [],
        })
        resp.raise_for_status()
        return resp.json()


    # ── Debug ─────────────────────────────────────────────────

    def debug_retrieval(self, question: str, document_ids: list[int]) -> dict:
        resp = self._post("/api/retrieval/debug", json={
            "question": question,
            "document_ids": document_ids,
        })
        resp.raise_for_status()
        return resp.json()

    def health_check(self) -> dict:
        resp = self._get("/health")
        resp.raise_for_status()
        return resp.json()

    # ── Analytics ─────────────────────────────────────────────

    def get_analytics_dashboard(self) -> dict:
        """Fetch aggregated analytics for the current user."""
        resp = self._get("/api/analytics/dashboard")
        resp.raise_for_status()
        return resp.json()

    # ── Export ────────────────────────────────────────────────

    def export_session_pdf(self, session_id: int) -> bytes:
        """Download a chat session as a PDF report (raw bytes)."""
        resp = self._get(f"/api/export/session/{session_id}")
        resp.raise_for_status()
        return resp.content

