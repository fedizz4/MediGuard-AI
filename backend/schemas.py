"""
Pydantic v2 Data Transfer Objects (DTOs) for MediGuard AI RAG API.
"""
from typing import List, Optional, Dict, Any
from uuid import uuid4
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict, field_validator


class ChunkCitation(BaseModel):
    """Metadata of a document chunk retrieved and cited in the response."""
    model_config = ConfigDict(frozen=True)
    chunk_id: str = Field(..., description="Unique chunk identifier in vector DB")
    document_id: str = Field(..., description="Source document identifier")
    score: float = Field(..., ge=0.0, le=1.0, description="RRF or Cross-Encoder relevance score")
    content_snippet: str = Field(..., max_length=500, description="Truncated chunk text snippet")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Custom payload metadata")


class QueryRequest(BaseModel):
    """Validated user chat request payload."""
    model_config = ConfigDict(str_strip_whitespace=True)
    session_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Conversation session UUID identifier"
    )
    prompt: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="User query text",
        examples=["Quel est le protocole de thrombolyse pour un AVC ischémique ?"]
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of final reranked chunks to inject in context"
    )
    filters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional payload filters for Qdrant / Elasticsearch"
    )

    @field_validator("prompt")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Le prompt ne peut pas être composé uniquement d'espaces.")
        return value


class QueryResponse(BaseModel):
    """Synchronous completion response format."""
    session_id: str
    query: str
    response: str
    citations: List[ChunkCitation] = Field(default_factory=list)
    latency_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthCheckResponse(BaseModel):
    """System health check and dependencies status."""
    status: str = Field(..., examples=["healthy", "degraded"])
    version: str = "1.0.0"
    services: Dict[str, bool] = Field(
        ...,
        description="Connectivity state for PostgreSQL, Qdrant and LLM provider"
    )
    timestamp: datetime = Field(default_factory=datetime.utcnow)