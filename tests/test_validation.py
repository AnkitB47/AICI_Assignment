"""
Tests for input validation.
Validates error handling for malformed inputs.
"""

import pytest
from fastapi.testclient import TestClient


class TestValidation:
    """Test input validation and error handling."""

    def test_malformed_json_returns_400(self, backend_client: TestClient, auth_headers: dict):
        """Test that malformed JSON in objects returns 400."""
        # Note: FastAPI will validate the JSON before it reaches our endpoint
        # We test with invalid structure (not a list)
        response = backend_client.put(
            "/session/objects",
            json={"objects": "not a list"},
            headers=auth_headers
        )
        assert response.status_code == 422  # Pydantic validation error
        
    def test_objects_not_array_returns_error(self, backend_client: TestClient, auth_headers: dict):
        """Test that non-array objects returns appropriate error."""
        response = backend_client.put(
            "/session/objects",
            json={"objects": {"key": "value"}},  # Object instead of array
            headers=auth_headers
        )
        assert response.status_code == 422

    def test_missing_objects_field_returns_error(self, backend_client: TestClient, auth_headers: dict):
        """Test that missing objects field returns error."""
        response = backend_client.put(
            "/session/objects",
            json={},
            headers=auth_headers
        )
        assert response.status_code == 422

    def test_empty_question_rejected(self, backend_client: TestClient, auth_headers: dict):
        """Test that empty question is rejected."""
        response = backend_client.post(
            "/ask",
            json={"question": ""},
            headers=auth_headers
        )
        assert response.status_code == 422

    def test_unauthorized_access_rejected(self, backend_client: TestClient):
        """Test that unauthorized access is rejected."""
        response = backend_client.get("/session")
        assert response.status_code == 401
        
        response = backend_client.put(
            "/session/objects",
            json={"objects": []}
        )
        assert response.status_code == 401
        
        response = backend_client.post(
            "/ask",
            json={"question": "test"}
        )
        assert response.status_code == 401

    def test_invalid_token_rejected(self, backend_client: TestClient):
        """Test that invalid token is rejected."""
        response = backend_client.get(
            "/session",
            headers={"Authorization": "Bearer invalid-token"}
        )
        assert response.status_code == 401


class TestAuthValidation:
    """Test authentication validation."""

    def test_short_username_rejected(self, backend_client: TestClient):
        """Test that short username is rejected."""
        response = backend_client.post(
            "/auth/register",
            json={"username": "ab", "password": "password123"}
        )
        assert response.status_code == 422

    def test_short_password_rejected(self, backend_client: TestClient):
        """Test that short password is rejected."""
        response = backend_client.post(
            "/auth/register",
            json={"username": "validuser", "password": "12345"}
        )
        assert response.status_code == 422

    def test_duplicate_username_rejected(self, backend_client: TestClient):
        """Test that duplicate username is rejected."""
        # First registration
        backend_client.post(
            "/auth/register",
            json={"username": "dupuser", "password": "password123"}
        )
        
        # Second registration with same username
        response = backend_client.post(
            "/auth/register",
            json={"username": "dupuser", "password": "password456"}
        )
        assert response.status_code == 400
        assert "already registered" in response.json()["detail"].lower()

    def test_wrong_password_rejected(self, backend_client: TestClient):
        """Test that wrong password is rejected."""
        # Register
        backend_client.post(
            "/auth/register",
            json={"username": "logintest", "password": "correct123"}
        )
        
        # Login with wrong password
        response = backend_client.post(
            "/auth/login",
            data={"username": "logintest", "password": "wrong123"}
        )
        assert response.status_code == 401
