"""
Tests for JSON schema compatibility.
Validates handling of LINE start/end and POLYLINE closed property.
"""

import pytest
import sys
import os

# Add backend path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from backend.app.sessions import compute_objects_summary


class TestJSONSchemaCompatibility:
    """Test AICI sample JSON schema compatibility."""

    def test_line_start_end_in_bounding_boxes(self):
        """
        Test that LINE objects with start/end keys are included in geometry.
        AICI format: {"type":"LINE", "layer":"...", "start":[x,y], "end":[x,y]}
        """
        objs = [
            {"type": "LINE", "layer": "Highway", "start": [0, 0], "end": [10, 10]}
        ]
        
        summary = compute_objects_summary(objs)
        
        # Highway must appear in layer_bounding_boxes
        assert "Highway" in summary["layer_bounding_boxes"], \
            "LINE with start/end must contribute to layer_bounding_boxes"
        
        # Check bbox values
        bbox = summary["layer_bounding_boxes"]["Highway"]
        assert bbox["min_x"] == 0.0
        assert bbox["max_x"] == 10.0
        assert bbox["min_y"] == 0.0
        assert bbox["max_y"] == 10.0

    def test_polyline_explicit_closed_property(self):
        """
        Test that POLYLINE respects explicit closed:true property.
        Even if first != last, closed:true should make is_closed=True.
        """
        objs = [
            {
                "type": "POLYLINE",
                "layer": "Walls",
                "points": [[0, 0], [5, 0], [5, 5]],  # Not closed by points
                "closed": True  # Explicit closed flag
            }
        ]
        
        summary = compute_objects_summary(objs)
        
        # Find the polyline detail
        assert len(summary["polyline_details"]) == 1
        detail = summary["polyline_details"][0]
        
        # Must respect explicit closed property
        assert detail["is_closed"] == True, \
            "POLYLINE with closed:true must have is_closed=True"

    def test_polyline_inferred_closed_fallback(self):
        """
        Test that POLYLINE without explicit closed property infers from first==last.
        """
        objs = [
            {
                "type": "POLYLINE",
                "layer": "Boundary",
                "points": [[0, 0], [10, 0], [10, 10], [0, 0]]  # Closed by points
                # No closed property
            }
        ]
        
        summary = compute_objects_summary(objs)
        
        detail = summary["polyline_details"][0]
        assert detail["is_closed"] == True, \
            "POLYLINE with first==last should infer is_closed=True"

    def test_polyline_not_closed(self):
        """
        Test that POLYLINE without closed property and non-matching endpoints is not closed.
        """
        objs = [
            {
                "type": "POLYLINE",
                "layer": "Open",
                "points": [[0, 0], [10, 0], [10, 10]]  # Not closed
            }
        ]
        
        summary = compute_objects_summary(objs)
        
        detail = summary["polyline_details"][0]
        assert detail["is_closed"] == False

    def test_mixed_aici_format(self):
        """
        Full integration test with AICI sample format.
        """
        objs = [
            {"type": "LINE", "layer": "Highway", "start": [0, 0], "end": [10, 10]},
            {
                "type": "POLYLINE",
                "layer": "Walls",
                "points": [[0, 0], [5, 0]],
                "closed": True
            },
            {
                "type": "POLYLINE",
                "layer": "Plot Boundary",
                "points": [[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]
            }
        ]
        
        summary = compute_objects_summary(objs)
        
        # Check counts
        assert summary["total_count"] == 3
        assert summary["counts_by_type"]["LINE"] == 1
        assert summary["counts_by_type"]["POLYLINE"] == 2
        
        # Check Highway bbox (from LINE start/end)
        assert "Highway" in summary["layer_bounding_boxes"]
        assert summary["layer_bounding_boxes"]["Highway"]["max_x"] == 10.0
        
        # Check Walls polyline with explicit closed
        walls_detail = next(d for d in summary["polyline_details"] if d["layer"] == "Walls")
        assert walls_detail["is_closed"] == True
        
        # Check Plot Boundary (inferred closed from first==last)
        boundary_detail = next(d for d in summary["polyline_details"] if d["layer"] == "Plot Boundary")
        assert boundary_detail["is_closed"] == True
        
        # Check Plot Boundary detection
        assert summary["plot_boundary"] is not None
        assert summary["plot_boundary"]["area"] == 10000.0

    def test_backward_compatibility_points_format(self):
        """
        Test that LINE objects with points format still work (backward compat).
        """
        objs = [
            {"type": "LINE", "layer": "OldFormat", "points": [[0, 0], [20, 20]]}
        ]
        
        summary = compute_objects_summary(objs)
        
        assert "OldFormat" in summary["layer_bounding_boxes"]
        assert summary["layer_bounding_boxes"]["OldFormat"]["max_x"] == 20.0
