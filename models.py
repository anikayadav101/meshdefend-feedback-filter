"""
Pydantic v2 data models for the async customer feedback processing pipeline.
"""

from typing import Optional
from pydantic import BaseModel, Field, PrivateAttr, field_validator


class FeedbackFile(BaseModel):
    """Represents a raw feedback file ingested from an external source."""

    file_id: str = Field(..., min_length=1)
    customer_name: str = Field(..., min_length=1)
    source_type: str = Field(..., min_length=1)
    raw_text: str
    date: Optional[str] = None


class FeedbackItem(BaseModel):
    """A single discrete feedback point extracted from a FeedbackFile."""

    item_id: str = Field(..., min_length=1)
    feedback_text: str = Field(..., min_length=1)
    category_hint: str
    customer_name: str = Field(..., min_length=1)
    file_id: str = Field(..., min_length=1)
    embedding: Optional[list[float]] = None

    @field_validator("embedding")
    @classmethod
    def embedding_must_be_nonempty_if_set(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        """Reject an explicitly passed empty list — None signals 'not yet computed'."""
        if v is not None and len(v) == 0:
            raise ValueError("embedding must be None or a non-empty list of floats")
        return v


class CapabilityCluster(BaseModel):
    """A cluster of feedback items grouped around a common product capability request."""

    cluster_id: str = Field(..., min_length=1)
    capability_name: str = Field(..., min_length=1)
    summary: str
    customer_quotes: list[str] = Field(default_factory=list)
    customers_requesting: list[str] = Field(default_factory=list)
    item_count: int = Field(..., ge=0)
    customer_count: int = Field(..., ge=0)
    _items: list[FeedbackItem] = PrivateAttr(default_factory=list)

    model_config = {"populate_by_name": True}

    def __init__(self, **data):
        items = data.pop("items", [])
        super().__init__(**data)
        self._items = items

    @property
    def items(self) -> list[FeedbackItem]:
        """Internal feedback items backing this cluster (not serialised by default)."""
        return self._items


class AnalysisResult(BaseModel):
    """Top-level output of the full feedback analysis pipeline."""

    ranked_capabilities: list[CapabilityCluster] = Field(default_factory=list)
    files_processed: int = Field(..., ge=0)
    total_items_extracted: int = Field(..., ge=0)
    total_clusters: int = Field(..., ge=0)
    processing_time_seconds: float = Field(..., ge=0.0)

    @field_validator("total_clusters")
    @classmethod
    def clusters_matches_ranked_list(cls, v: int, info) -> int:
        """Ensure total_clusters is consistent with the length of ranked_capabilities."""
        ranked = (info.data or {}).get("ranked_capabilities")
        if ranked is not None and v != len(ranked):
            raise ValueError(
                f"total_clusters ({v}) does not match len(ranked_capabilities) ({len(ranked)})"
            )
        return v
