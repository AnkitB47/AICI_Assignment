"""
Tests for session management functionality.
Validates that session updates work correctly between queries.
"""

import pytest
from fastapi.testclient import TestClient


class TestSessionUpdates:
    """Test session object updates and query behavior."""

    def test_session_object_updates(self, backend_client: TestClient, auth_headers: dict):
        """
        Test that session updates work correctly:
        1. PUT objects A
        2. Verify session reflects objects A
        3. PUT objects B (changed)
        4. Verify session reflects objects B
        """
        # First set of objects
        objects_a = [
            {"type": "POLYLINE", "layer": "Walls", "points": [[0, 0], [10, 0]]}
        ]
        
        response = backend_client.put(
            "/session/objects",
            json={"objects": objects_a},
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert data["objects_count"] == 1
        assert data["objects_summary"]["counts_by_layer"]["Walls"] == 1
        
        # Second set of objects (different)
        objects_b = [
            {"type": "POLYLINE", "layer": "Walls", "points": [[0, 0], [10, 0]]},
            {"type": "POLYLINE", "layer": "Walls", "points": [[20, 0], [30, 0]]},
            {"type": "LINE", "layer": "Highway", "points": [[0, -5], [30, -5]]}
        ]
        
        response = backend_client.put(
            "/session/objects",
            json={"objects": objects_b},
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert data["objects_count"] == 3
        assert data["objects_summary"]["counts_by_layer"]["Walls"] == 2
        assert data["objects_summary"]["counts_by_layer"]["Highway"] == 1

    def test_session_state_retrieval(self, backend_client: TestClient, auth_headers: dict):
        """Test that session state can be retrieved."""
        # First update objects
        backend_client.put(
            "/session/objects",
            json={"objects": [{"type": "POINT", "layer": "Test"}]},
            headers=auth_headers
        )
        
        # Get session
        response = backend_client.get("/session", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        assert "session_id" in data
        assert "objects_count" in data

    def test_empty_objects_update(self, backend_client: TestClient, auth_headers: dict):
        """Test updating with empty objects list."""
        response = backend_client.put(
            "/session/objects",
            json={"objects": []},
            headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert data["objects_count"] == 0

    def test_objects_summary_computation(self, backend_client: TestClient, auth_headers: dict):
        """Test that objects summary is computed correctly."""
        objects = [
            {
                "type": "POLYLINE",
                "layer": "Plot Boundary",
                "points": [[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]
            },
            {"type": "LINE", "layer": "Walls", "points": [[10, 10], [90, 10]]},
            {"type": "LINE", "layer": "Walls", "points": [[10, 90], [90, 90]]}
        ]
        
        response = backend_client.put(
            "/session/objects",
            json={"objects": objects},
            headers=auth_headers
        )
        assert response.status_code == 200
        summary = response.json()["objects_summary"]
        
        # Check counts
        assert summary["total_count"] == 3
        assert summary["counts_by_type"]["POLYLINE"] == 1
        assert summary["counts_by_type"]["LINE"] == 2
        
        # Check layers
        assert "Plot Boundary" in summary["unique_layers"]
        assert "Walls" in summary["unique_layers"]
        
        # Check plot boundary detection
        assert summary["plot_boundary"] is not None
        assert summary["plot_boundary"]["is_closed"] == True
        assert summary["plot_boundary"]["area"] == 10000.0  # 100x100
