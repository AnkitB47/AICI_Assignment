"""
Pytest configuration and fixtures.
"""

import os
import sys
from typing import Generator

import pytest
from fastapi.testclient import TestClient

# Set environment variables before imports
os.environ["FAKE_LLM"] = "true"
os.environ["JWT_SECRET"] = "test-secret-key"
os.environ["AGENT_SERVICE_URL"] = "http://localhost:8001"

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))


@pytest.fixture
def backend_client() -> Generator:
    """Create a test client for the backend service."""
    from backend.app.main import app
    with TestClient(app) as client:
        yield client


@pytest.fixture
def agent_client() -> Generator:
    """Create a test client for the agent service."""
    from agent.app.server import app
    with TestClient(app) as client:
        yield client


@pytest.fixture
def auth_headers(backend_client: TestClient) -> dict:
    """Register a test user and return auth headers."""
    # Register user
    response = backend_client.post(
        "/auth/register",
        json={"username": "testuser", "password": "testpass123"}
    )
    
    if response.status_code == 400:  # User already exists
        response = backend_client.post(
            "/auth/login",
            data={"username": "testuser", "password": "testpass123"}
        )
    
    assert response.status_code in (200, 201)
    token = response.json()["access_token"]
    
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def sample_objects() -> list:
    """Sample drawing objects for testing."""
    return [
        {
            "type": "POLYLINE",
            "layer": "Walls",
            "points": [[0, 0], [10, 0], [10, 8], [0, 8], [0, 0]]
        },
        {
            "type": "POLYLINE",
            "layer": "Plot Boundary",
            "points": [[-5, -5], [20, -5], [20, 15], [-5, 15], [-5, -5]]
        }
    ]


@pytest.fixture
def sample_objects_updated() -> list:
    """Updated sample objects with more items."""
    return [
        {
            "type": "POLYLINE",
            "layer": "Walls",
            "points": [[0, 0], [10, 0], [10, 8], [0, 8], [0, 0]]
        },
        {
            "type": "POLYLINE",
            "layer": "Walls",
            "points": [[15, 0], [25, 0], [25, 8], [15, 8], [15, 0]]
        },
        {
            "type": "LINE",
            "layer": "Highway",
            "points": [[-10, -5], [30, -5]]
        }
    ]
