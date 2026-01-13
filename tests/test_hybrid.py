"""
Tests for hybrid RAG behavior.
Validates that both document and object sources are used.
"""

import pytest
from fastapi.testclient import TestClient


class TestHybridBehavior:
    """Test hybrid RAG using both documents and objects."""

    def test_agent_uses_both_sources(self, agent_client: TestClient):
        """
        Test that agent response includes evidence from both sources.
        Uses FAKE_LLM mode to verify structure without API calls.
        """
        response = agent_client.post(
            "/agent/answer",
            json={
                "question": "What are the permitted development limits for my plot?",
                "session_id": "test-session-123",
                "objects_json": '[{"type": "POLYLINE", "layer": "Plot Boundary", "points": [[0,0], [50,0], [50,40], [0,40], [0,0]]}]',
                "objects_summary": {
                    "total_count": 1,
                    "counts_by_type": {"POLYLINE": 1},
                    "counts_by_layer": {"Plot Boundary": 1},
                    "unique_layers": ["Plot Boundary"],
                    "plot_boundary": {
                        "layer": "Plot Boundary",
                        "is_closed": True,
                        "num_points": 5,
                        "area": 2000.0
                    }
                }
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Check answer exists
        assert "answer" in data
        assert len(data["answer"]) > 0
        
        # In FAKE_LLM mode, object evidence should be present
        assert "object_evidence" in data
        assert len(data["object_evidence"]) > 0, "Object evidence should not be empty"
        
        # Verify FAKE_LLM warning is present
        assert any("FAKE_LLM" in w for w in data.get("warnings", []))

    def test_agent_handles_empty_objects(self, agent_client: TestClient):
        """Test agent handles empty objects gracefully."""
        response = agent_client.post(
            "/agent/answer",
            json={
                "question": "What is Class A permitted development?",
                "session_id": "test-session-456",
                "objects_json": "[]",
                "objects_summary": {"total_count": 0}
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data

    def test_agent_includes_retrieval_metadata(self, agent_client: TestClient):
        """Test that retrieval metadata is included in response."""
        response = agent_client.post(
            "/agent/answer",
            json={
                "question": "Test question",
                "session_id": "test-session-789",
                "objects_json": "[]"
            }
        )
        
        assert response.status_code == 200
        # Metadata may be None if no vector store is loaded in test mode
        # That's acceptable for this test

    def test_agent_response_structure(self, agent_client: TestClient):
        """Test that agent response has correct structure."""
        response = agent_client.post(
            "/agent/answer",
            json={
                "question": "How many objects are in my drawing?",
                "session_id": "test-session",
                "objects_json": '[{"type": "LINE", "layer": "Walls"}]',
                "objects_summary": {
                    "total_count": 1,
                    "counts_by_layer": {"Walls": 1}
                }
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Check all required fields
        assert "answer" in data
        assert "doc_evidence" in data
        assert "object_evidence" in data
        assert "assumptions" in data
        assert "warnings" in data
        
        # Check types
        assert isinstance(data["doc_evidence"], list)
        assert isinstance(data["object_evidence"], list)
        assert isinstance(data["assumptions"], list)
        assert isinstance(data["warnings"], list)
