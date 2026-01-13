"""
Session management module.
Handles ephemeral JSON object storage per user session (in-memory only).
"""

import json
import logging
from typing import Any, Optional

from .models import User

logger = logging.getLogger(__name__)

# In-memory session storage: user_id -> session data
sessions_db: dict[str, dict[str, Any]] = {}


def get_session(user: User) -> dict[str, Any]:
    """
    Get or create a session for the user.
    Returns the session data dictionary.
    """
    if user.user_id not in sessions_db:
        sessions_db[user.user_id] = {
            "session_id": f"session-{user.user_id[:8]}",
            "user_id": user.user_id,
            "username": user.username,
            "objects": [],
            "objects_summary": None
        }
    return sessions_db[user.user_id]


def update_session_objects(user: User, objects: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Update the ephemeral objects for a user's session.
    Computes a summary of the objects for efficient LLM reasoning.
    """
    session = get_session(user)
    session["objects"] = objects
    session["objects_summary"] = compute_objects_summary(objects)
    logger.info(f"Updated session {session['session_id']} with {len(objects)} objects")
    return session


def compute_objects_summary(objects: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute a derived summary from the objects list for efficient LLM reasoning.
    
    Includes:
    - Counts by type and layer
    - Unique layers list
    - For POLYLINE: closed status, point counts
    - Bounding boxes per layer
    - Plot Boundary detection with area calculation
    """
    if not objects:
        return {
            "total_count": 0,
            "counts_by_type": {},
            "counts_by_layer": {},
            "unique_layers": [],
            "layer_bounding_boxes": {},
            "polyline_details": [],
            "plot_boundary": None
        }
    
    counts_by_type: dict[str, int] = {}
    counts_by_layer: dict[str, int] = {}
    layer_points: dict[str, list[tuple[float, float]]] = {}
    polyline_details: list[dict[str, Any]] = []
    plot_boundary = None
    
    for i, obj in enumerate(objects):
        obj_type = obj.get("type", "UNKNOWN")
        layer = obj.get("layer", "default")
        
        # Count by type
        counts_by_type[obj_type] = counts_by_type.get(obj_type, 0) + 1
        
        # Count by layer
        counts_by_layer[layer] = counts_by_layer.get(layer, 0) + 1
        
        # Collect points for bounding box
        points = obj.get("points", [])
        # Handle LINE objects with start/end instead of points
        if not points and obj_type == "LINE":
            start = obj.get("start")
            end = obj.get("end")
            if start and end:
                points = [start, end]
        if points:
            if layer not in layer_points:
                layer_points[layer] = []
            for pt in points:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    layer_points[layer].append((float(pt[0]), float(pt[1])))
        
        # Polyline-specific analysis
        if obj_type == "POLYLINE" and points:
            # Check explicit closed property first, then infer from first==last
            is_closed = bool(obj.get("closed", False))
            if not is_closed and len(points) >= 2:
                first = points[0]
                last = points[-1]
                if isinstance(first, (list, tuple)) and isinstance(last, (list, tuple)):
                    is_closed = (first[0] == last[0] and first[1] == last[1])
            
            detail = {
                "index": i,
                "layer": layer,
                "num_points": len(points),
                "is_closed": is_closed
            }
            polyline_details.append(detail)
            
            # Detect Plot Boundary
            if layer.lower() in ["plot boundary", "plotboundary", "plot_boundary", "boundary"]:
                area = None
                if is_closed and len(points) >= 3:
                    area = compute_polygon_area(points)
                
                bbox = compute_bounding_box(points)
                plot_boundary = {
                    "layer": layer,
                    "is_closed": is_closed,
                    "num_points": len(points),
                    "bounding_box": bbox,
                    "area": area
                }
    
    # Compute bounding boxes per layer
    layer_bounding_boxes = {}
    for layer, pts in layer_points.items():
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            layer_bounding_boxes[layer] = {
                "min_x": min(xs),
                "max_x": max(xs),
                "min_y": min(ys),
                "max_y": max(ys)
            }
    
    return {
        "total_count": len(objects),
        "counts_by_type": counts_by_type,
        "counts_by_layer": counts_by_layer,
        "unique_layers": list(counts_by_layer.keys()),
        "layer_bounding_boxes": layer_bounding_boxes,
        "polyline_details": polyline_details,
        "plot_boundary": plot_boundary
    }


def compute_bounding_box(points: list) -> Optional[dict[str, float]]:
    """Compute bounding box from a list of points."""
    if not points:
        return None
    
    valid_points = []
    for pt in points:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            valid_points.append((float(pt[0]), float(pt[1])))
    
    if not valid_points:
        return None
    
    xs = [p[0] for p in valid_points]
    ys = [p[1] for p in valid_points]
    
    return {
        "min_x": min(xs),
        "max_x": max(xs),
        "min_y": min(ys),
        "max_y": max(ys)
    }


def compute_polygon_area(points: list) -> Optional[float]:
    """
    Compute the area of a polygon using the Shoelace formula.
    Assumes points form a closed polygon.
    """
    try:
        valid_points = []
        for pt in points:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                valid_points.append((float(pt[0]), float(pt[1])))
        
        if len(valid_points) < 3:
            return None
        
        # Shoelace formula
        n = len(valid_points)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += valid_points[i][0] * valid_points[j][1]
            area -= valid_points[j][0] * valid_points[i][1]
        
        return abs(area) / 2.0
    except Exception:
        return None


def get_session_summary(user: User) -> dict[str, Any]:
    """Get a summary of the current session state."""
    session = get_session(user)
    return {
        "session_id": session["session_id"],
        "user_id": session["user_id"],
        "username": session["username"],
        "objects_count": len(session["objects"]),
        "objects_summary": session["objects_summary"]
    }


def get_session_objects(user: User) -> list[dict[str, Any]]:
    """Get the current objects in the session."""
    session = get_session(user)
    return session["objects"]


def get_session_objects_json(user: User) -> str:
    """Get the current objects as a JSON string."""
    return json.dumps(get_session_objects(user), indent=2)
