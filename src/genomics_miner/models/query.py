"""Input query models."""

from pydantic import BaseModel, Field


class SearchQuery(BaseModel):
    """User search query for genomics datasets."""

    data_type: str = Field(
        ...,
        description="Type of genomics data (e.g., scRNA-seq, ATAC-seq, multiome)",
    )
    tissue: str | None = Field(
        None,
        description="Optional tissue/organ filter (UBERON term or free text)",
    )
    cell_type: str | None = Field(
        None,
        description="Optional cell type filter (Cell Ontology term or free text)",
    )
    research_question: str = Field(
        ...,
        description="Research question to evaluate datasets against",
    )
    keywords: list[str] | None = Field(
        None,
        description="Optional additional search keywords",
    )
    sources: list[str] | None = Field(
        None,
        description="Data sources to search (e.g., ['geo', 'cellxgene'])",
    )
