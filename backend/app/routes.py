"""
API routes for session and Q&A endpoints.
"""

import json
import logging
import os
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, status

from .auth import get_current_user
from .models import (
    AgentResponse,
    AskRequest,
    AskResponse,
    ObjectsUpdate,
    SessionState,
    User,
)
from .sessions import (
    get_session,
    get_session_objects,
    get_session_objects_json,
    get_session_summary,
    update_session_objects,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Session & Q&A"])

# Agent service URL
AGENT_SERVICE_URL = os.getenv("AGENT_SERVICE_URL", "http://agent:8001")


@router.get("/session", response_model=SessionState)
async def get_current_session(current_user: User = Depends(get_current_user)) -> SessionState:
    """
    Get the current session state for the authenticated user.
    Returns session ID, object count, and summary.
    """
    summary = get_session_summary(current_user)
    return SessionState(
        session_id=summary["session_id"],
        user_id=summary["user_id"],
        username=summary["username"],
        objects_count=summary["objects_count"],
        objects_summary=summary["objects_summary"]
    )


@router.put("/session/objects", response_model=SessionState)
async def update_objects(
    data: ObjectsUpdate,
    current_user: User = Depends(get_current_user)
) -> SessionState:
    """
    Update the ephemeral objects for the current session.
    Validates the JSON structure and stores objects in-memory.
    """
    try:
        # Validate that objects is a list
        if not isinstance(data.objects, list):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Objects must be a JSON array"
            )
        
        # Validate each object has required structure
        for i, obj in enumerate(data.objects):
            if not isinstance(obj, dict):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Object at index {i} must be a JSON object"
                )
        
        # Update session
        session = update_session_objects(current_user, data.objects)
        
        return SessionState(
            session_id=session["session_id"],
            user_id=session["user_id"],
            username=session["username"],
            objects_count=len(session["objects"]),
            objects_summary=session["objects_summary"]
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating objects: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON structure: {str(e)}"
        )


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    current_user: User = Depends(get_current_user)
) -> AskResponse:
    """
    Ask a question using the hybrid RAG system.
    Forwards the question and current session objects to the Agent service.
    """
    session = get_session(current_user)
    session_id = session["session_id"]
    objects = get_session_objects(current_user)
    objects_json = get_session_objects_json(current_user)
    
    try:
        # Call the agent service
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{AGENT_SERVICE_URL}/agent/answer",
                json={
                    "question": request.question,
                    "session_id": session_id,
                    "objects_json": objects_json,
                    "objects_summary": session["objects_summary"]
                }
            )
            
            if response.status_code != 200:
                error_detail = response.text
                logger.error(f"Agent service error: {error_detail}")
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Agent service error: {error_detail}"
                )
            
            agent_response = response.json()
        
        return AskResponse(
            answer=agent_response.get("answer", ""),
            doc_evidence=agent_response.get("doc_evidence", []),
            object_evidence=agent_response.get("object_evidence", []),
            assumptions=agent_response.get("assumptions", []),
            warnings=agent_response.get("warnings", []),
            session_id=session_id,
            debug={
                "objects_count": len(objects),
                "retrieval_metadata": agent_response.get("retrieval_metadata")
            }
        )
    
    except httpx.TimeoutException:
        logger.error("Agent service timeout")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Agent service timeout"
        )
    except httpx.ConnectError:
        logger.error("Cannot connect to agent service")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent service unavailable"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calling agent service: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
