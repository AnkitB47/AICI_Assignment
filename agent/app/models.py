"""
Pydantic models for the Agent service.
Defines request/response schemas for the hybrid RAG agent.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field


class DocEvidence(BaseModel):
    """Evidence extracted from PDF documents."""
    section_title: str = Field(..., description="Title or heading of the document section")
    snippet: str = Field(..., description="Relevant text snippet from the document")


class ObjectEvidence(BaseModel):
    """Evidence derived from ephemeral objects."""
    fact: str = Field(..., description="Fact derived from the objects")


class AgentRequest(BaseModel):
    """Request model for the agent answer endpoint."""
    question: str = Field(..., description="The user's question")
    session_id: str = Field(..., description="Session identifier")
    objects_json: str = Field(default="[]", description="JSON string of ephemeral objects")
    objects_summary: Optional[dict[str, Any]] = Field(
        default=None, 
        description="Pre-computed summary of objects"
    )


class AgentResponse(BaseModel):
    """Response model from the agent service."""
    answer: str = Field(..., description="The final answer to the question")
    doc_evidence: list[DocEvidence] = Field(
        default_factory=list,
        description="Evidence from PDF documents"
    )
    object_evidence: list[ObjectEvidence] = Field(
        default_factory=list,
        description="Evidence from ephemeral objects"
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions made in the answer"
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Warnings or caveats"
    )
    retrieval_metadata: Optional[dict[str, Any]] = Field(
        default=None,
        description="Metadata about the retrieval process"
    )


class RetrievedChunk(BaseModel):
    """A retrieved document chunk with metadata."""
    content: str
    section_title: Optional[str] = None
    page: Optional[int] = None
    score: Optional[float] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
