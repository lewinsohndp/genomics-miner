"""Ranked result models."""

from pydantic import BaseModel, Field

from genomics_miner.models.dataset import DatasetMetadata


class RankedResult(BaseModel):
    """Ranked dataset result with relevance score and rationale."""

    dataset: DatasetMetadata = Field(..., description="Dataset metadata")
    relevance_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Relevance score (0-100)",
    )
    ranking_rationale: str = Field(
        ...,
        description="Explanation of relevance with literature context",
    )
    cited_papers: list[str] = Field(
        default_factory=list,
        description="PMIDs of papers cited in rationale",
    )
