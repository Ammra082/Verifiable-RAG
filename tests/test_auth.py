"""
Verifiable RAG — Auth Tests
Tests: register, login, duplicate email/username, weak password, protected routes
"""

import pytest


class TestRegister:
    def test_register_success(self, client):
        resp = client.post("/api/auth/register", json={
            "email": "newuser@example.com",
            "username": "newuser",
            "password": "StrongPass1",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["email"] == "newuser@example.com"
        assert data["username"] == "newuser"
        assert "id" in data
        assert "hashed_password" not in data

    def test_register_duplicate_email(self, client):
        payload = {"email": "dup@example.com", "username": "dup1", "password": "StrongPass1"}
        client.post("/api/auth/register", json=payload)

        payload["username"] = "dup2"
        resp = client.post("/api/auth/register", json=payload)
        assert resp.status_code == 409
        assert "email" in resp.json()["detail"].lower()

    def test_register_duplicate_username(self, client):
        client.post("/api/auth/register", json={
            "email": "user_a@example.com", "username": "sharedname", "password": "StrongPass1"
        })
        resp = client.post("/api/auth/register", json={
            "email": "user_b@example.com", "username": "sharedname", "password": "StrongPass1"
        })
        assert resp.status_code == 409
        assert "username" in resp.json()["detail"].lower()

    def test_register_weak_password_no_uppercase(self, client):
        resp = client.post("/api/auth/register", json={
            "email": "weak@example.com", "username": "weakpass", "password": "password1",
        })
        assert resp.status_code == 422

    def test_register_weak_password_too_short(self, client):
        resp = client.post("/api/auth/register", json={
            "email": "short@example.com", "username": "shortpass", "password": "Ab1",
        })
        assert resp.status_code == 422

    def test_register_invalid_email(self, client):
        resp = client.post("/api/auth/register", json={
            "email": "not-an-email", "username": "bademail", "password": "StrongPass1",
        })
        assert resp.status_code == 422


class TestLogin:
    def test_login_success(self, client, registered_user):
        resp = client.post("/api/auth/login", json=registered_user)
        assert resp.status_code == 200
        data = resp.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["expires_in"] > 0

    def test_login_wrong_password(self, client, registered_user):
        resp = client.post("/api/auth/login", json={
            "email": registered_user["email"],
            "password": "WrongPassword999",
        })
        assert resp.status_code == 401

    def test_login_nonexistent_email(self, client):
        resp = client.post("/api/auth/login", json={
            "email": "nobody@example.com",
            "password": "SomePass1",
        })
        assert resp.status_code == 401


class TestProtectedRoutes:
    def test_get_me_without_token(self, client):
        resp = client.get("/api/auth/me")
        assert resp.status_code == 401

    def test_get_me_with_invalid_token(self, client):
        resp = client.get("/api/auth/me", headers={"Authorization": "Bearer totally-fake-token"})
        assert resp.status_code == 401

    def test_get_me_with_valid_token(self, client, auth_headers):
        resp = client.get("/api/auth/me", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "email" in data
        assert "id" in data

    def test_list_documents_without_token(self, client):
        resp = client.get("/api/documents/")
        assert resp.status_code == 401

    def test_chat_without_token(self, client):
        resp = client.post("/api/chat/", json={
            "question": "test", "document_ids": [1]
        })
        assert resp.status_code == 401
