"""Dataset metadata models."""

from pydantic import BaseModel, Field


class AccessibilityInfo(BaseModel):
    """Dataset accessibility information."""

    is_available: bool = Field(..., description="Whether dataset is available for download")
    formats: list[str] = Field(default_factory=list, description="Available data formats")
    requires_auth: bool = Field(False, description="Whether authentication is required")
    notes: str = Field("", description="Additional accessibility notes")


class DatasetMetadata(BaseModel):
    """Metadata for a genomics dataset."""

    dataset_id: str = Field(..., description="Unique dataset identifier")
    source: str = Field(..., description="Data source (e.g., 'geo', 'cellxgene')")
    title: str = Field(..., description="Dataset title")
    description: str = Field("", description="Dataset description")
    data_type: str = Field(..., description="Type of genomics data")
    organism: str = Field("", description="Organism (e.g., 'Homo sapiens')")
    tissue: str = Field("", description="Tissue/organ")
    cell_types: list[str] = Field(default_factory=list, description="Cell types present")
    sample_count: int | None = Field(None, description="Number of samples")
    cell_count: int | None = Field(None, description="Number of cells (for single-cell data)")
    publication_pmid: str | None = Field(None, description="PubMed ID of associated publication")
    publication_title: str = Field("", description="Title of associated publication")
    abstract: str = Field("", description="Publication abstract")
    url: str = Field("", description="URL to dataset page")
    accessibility: AccessibilityInfo | None = Field(None, description="Accessibility information")
