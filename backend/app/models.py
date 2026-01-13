"""
Pydantic models for the backend API.
Defines request/response schemas for authentication, sessions, and Q&A.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field


class UserCreate(BaseModel):
    """Request model for user registration."""
    username: str = Field(..., min_length=3, max_length=50, description="Unique username")
    password: str = Field(..., min_length=6, description="User password")


class UserLogin(BaseModel):
    """Request model for user login."""
    username: str
    password: str


class Token(BaseModel):
    """Response model for authentication token."""
    access_token: str
    token_type: str = "bearer"


class TokenData(BaseModel):
    """Internal model for decoded token data."""
    username: Optional[str] = None
    user_id: Optional[str] = None


class User(BaseModel):
    """Internal user representation."""
    user_id: str
    username: str
    hashed_password: str


class SessionState(BaseModel):
    """Response model for session state."""
    session_id: str
    user_id: str
    username: str
    objects_count: int
    objects_summary: Optional[dict[str, Any]] = None


class ObjectsUpdate(BaseModel):
    """Request model for updating session objects."""
    objects: list[dict[str, Any]] = Field(
        ..., 
        description="List of drawing objects (JSON array)"
    )


class AskRequest(BaseModel):
    """Request model for asking a question."""
    question: str = Field(..., min_length=1, description="The question to ask")


class DocEvidence(BaseModel):
    """Evidence extracted from documents."""
    section_title: str
    snippet: str


class ObjectEvidence(BaseModel):
    """Evidence derived from objects."""
    fact: str


class AgentResponse(BaseModel):
    """Response from the agent service."""
    answer: str
    doc_evidence: list[DocEvidence] = []
    object_evidence: list[ObjectEvidence] = []
    assumptions: list[str] = []
    warnings: list[str] = []
    retrieval_metadata: Optional[dict[str, Any]] = None


class AskResponse(BaseModel):
    """Response model for the /ask endpoint."""
    answer: str
    doc_evidence: list[DocEvidence] = []
    object_evidence: list[ObjectEvidence] = []
    assumptions: list[str] = []
    warnings: list[str] = []
    session_id: str
    debug: Optional[dict[str, Any]] = None


class ErrorResponse(BaseModel):
    """Standard error response."""
    detail: str
    error_code: Optional[str] = None
