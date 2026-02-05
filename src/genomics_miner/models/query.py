"""Input query models."""

from pydantic import BaseModel, Field


class SearchQuery(BaseModel):
    """User search query for genomics datasets."""

    data_type: str = Field(
        ...,
        description="Type of genomics data (e.g., scRNA-seq, ATAC-seq, multiome)",
    )
    must_haves: str | None = Field(
        None,
        description="Strict requirements: modality, species, cell type, tissue (free text, e.g. 'human, T cells, lung')",
    )
    research_question: str = Field(
        ...,
        description="Research question to evaluate datasets against",
    )
    sources: list[str] | None = Field(
        None,
        description="Data sources to search (e.g., ['geo', 'cellxgene'])",
    )
