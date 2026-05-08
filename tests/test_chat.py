"""
Verifiable RAG — Chat Response Schema Tests
Tests: schema validation, empty docs rejection, session listing
"""

import pytest


class TestChatSchema:
    def test_chat_empty_question_rejected(self, client, auth_headers):
        resp = client.post("/api/chat/", json={
            "question": "   ",
            "document_ids": [1],
        }, headers=auth_headers)
        assert resp.status_code == 400

    def test_chat_no_documents_rejected(self, client, auth_headers):
        resp = client.post("/api/chat/", json={
            "question": "What is in the document?",
            "document_ids": [],
        }, headers=auth_headers)
        assert resp.status_code == 400
        assert "document" in resp.json()["detail"].lower()

    def test_chat_invalid_document_ids(self, client, auth_headers):
        """Chat with document IDs that don't belong to the user."""
        resp = client.post("/api/chat/", json={
            "question": "What is in the document?",
            "document_ids": [99998, 99999],
        }, headers=auth_headers)
        # Should be 400 (validation) not 500 (server error)
        assert resp.status_code in (400, 404)

    def test_list_sessions_authenticated(self, client, auth_headers):
        resp = client.get("/api/chat/sessions", headers=auth_headers)
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_list_sessions_unauthenticated(self, client):
        resp = client.get("/api/chat/sessions")
        assert resp.status_code == 401

    def test_session_messages_not_found(self, client, auth_headers):
        resp = client.get("/api/chat/sessions/99999/messages", headers=auth_headers)
        assert resp.status_code == 404

    def test_delete_session_not_found(self, client, auth_headers):
        resp = client.delete("/api/chat/sessions/99999", headers=auth_headers)
        assert resp.status_code == 404


class TestRetrievalDebug:
    def test_debug_requires_auth(self, client):
        resp = client.post("/api/retrieval/debug", json={
            "question": "test", "document_ids": [1]
        })
        assert resp.status_code == 401

    def test_debug_empty_docs_rejected(self, client, auth_headers):
        resp = client.post("/api/retrieval/debug", json={
            "question": "test",
            "document_ids": [],
        }, headers=auth_headers)
        assert resp.status_code == 400
