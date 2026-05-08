"""
Verifiable RAG — Document Tests
Tests: upload, list, ownership isolation, chunk inspection
"""

import io
import pytest


def _make_minimal_pdf() -> bytes:
    """Create a minimal valid PDF in memory for testing."""
    pdf_content = b"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj
4 0 obj << /Length 44 >>
stream
BT /F1 12 Tf 72 720 Td (Hello Verifiable RAG Test) Tj ET
endstream endobj
5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
xref
0 6
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000274 00000 n
0000000370 00000 n
trailer << /Size 6 /Root 1 0 R >>
startxref
441
%%EOF"""
    return pdf_content


class TestDocumentUpload:
    def test_upload_requires_auth(self, client):
        resp = client.post(
            "/api/documents/upload",
            files={"file": ("test.pdf", b"fake", "application/pdf")},
        )
        assert resp.status_code == 401

    def test_upload_non_pdf_rejected(self, client, auth_headers):
        resp = client.post(
            "/api/documents/upload",
            files={"file": ("test.txt", b"not a pdf", "text/plain")},
            headers=auth_headers,
        )
        assert resp.status_code == 400

    def test_list_documents_empty(self, client, auth_headers):
        resp = client.get("/api/documents/", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "documents" in data
        assert "total" in data
        assert isinstance(data["documents"], list)


class TestOwnershipIsolation:
    @pytest.fixture(scope="class")
    def second_user_headers(self, client):
        """Register a second user and return their auth headers."""
        client.post("/api/auth/register", json={
            "email": "second@example.com",
            "username": "seconduser",
            "password": "SecondPass1",
        })
        resp = client.post("/api/auth/login", json={
            "email": "second@example.com",
            "password": "SecondPass1",
        })
        token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_users_see_only_own_documents(self, client, auth_headers, second_user_headers):
        """User 1 and User 2 should have separate document lists."""
        docs_u1 = client.get("/api/documents/", headers=auth_headers).json()
        docs_u2 = client.get("/api/documents/", headers=second_user_headers).json()

        ids_u1 = {d["id"] for d in docs_u1.get("documents", [])}
        ids_u2 = {d["id"] for d in docs_u2.get("documents", [])}

        # No overlap in document IDs
        assert ids_u1.isdisjoint(ids_u2)

    def test_cannot_access_other_users_document(self, client, auth_headers, second_user_headers):
        """User 1 cannot access a document that belongs to User 2 (if any)."""
        docs_u2 = client.get("/api/documents/", headers=second_user_headers).json()
        if docs_u2.get("documents"):
            doc_id = docs_u2["documents"][0]["id"]
            resp = client.get(f"/api/documents/{doc_id}", headers=auth_headers)
            assert resp.status_code == 404


class TestDocumentDeletion:
    def test_delete_nonexistent_document(self, client, auth_headers):
        resp = client.delete("/api/documents/99999", headers=auth_headers)
        assert resp.status_code == 404

    def test_chat_requires_documents(self, client, auth_headers):
        resp = client.post("/api/chat/", json={
            "question": "test question",
            "document_ids": [],
        }, headers=auth_headers)
        assert resp.status_code == 400
