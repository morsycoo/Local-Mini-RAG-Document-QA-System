"""Data models for semantic retrieval."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RetrievalResult(BaseModel):
    """A single ranked result returned by semantic retrieval."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str
    metadata: dict[str, Any]
    distance: float
