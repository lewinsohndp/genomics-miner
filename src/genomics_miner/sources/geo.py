"""GEO (Gene Expression Omnibus) data source connector."""

import asyncio
from typing import Any

from Bio import Entrez
import GEOparse

from genomics_miner.config import settings
from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class GEOSource(DataSource):
    """GEO data source connector using GEOparse and Entrez."""

    def __init__(self):
        """Initialize GEO source with NCBI credentials."""
        Entrez.email = settings.ncbi_email
        if settings.ncbi_api_key:
            Entrez.api_key = settings.ncbi_api_key

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search GEO for datasets."""
        # Build search query
        query_parts = []
        
        # Add data type keywords
        if data_type:
            query_parts.append(f'"{data_type}"[All Fields]')
        
        # Add keywords
        for keyword in keywords:
            query_parts.append(f'"{keyword}"[All Fields]')
        
        # Add tissue filter if provided
        if tissue:
            query_parts.append(f'"{tissue}"[All Fields]')
        
        # Add cell type filter if provided
        if cell_type:
            query_parts.append(f'"{cell_type}"[All Fields]')
        
        query = " AND ".join(query_parts) if query_parts else "*"
        
        # Search GEO DataSets database
        loop = asyncio.get_event_loop()
        handle = await loop.run_in_executor(
            None,
            lambda: Entrez.esearch(db="gds", term=query, retmax=50, retmode="xml")
        )
        
        try:
            record = await loop.run_in_executor(None, Entrez.read, handle)
            handle.close()
            
            ids = record.get("IdList", [])
            if not ids:
                return []
            
            # Fetch summaries for the datasets
            handle = await loop.run_in_executor(
                None,
                lambda: Entrez.esummary(db="gds", id=",".join(ids))
            )
            
            summaries = await loop.run_in_executor(None, Entrez.read, handle)
            handle.close()
            
            datasets = []
            for summary in summaries:
                try:
                    dataset = await self._parse_geo_summary(summary)
                    if dataset:
                        datasets.append(dataset)
                except Exception as e:
                    # Log error but continue processing other datasets
                    continue
            
            return datasets
            
        except Exception as e:
            # Return empty list on error
            return []

    async def _parse_geo_summary(self, summary: dict[str, Any]) -> DatasetMetadata | None:
        """Parse GEO summary record into DatasetMetadata."""
        try:
            dataset_id = summary.get("Accession", "")
            if not dataset_id:
                return None
            
            title = summary.get("title", "")
            summary_text = summary.get("summary", "")
            organism = summary.get("taxon", "")
            
            # Extract sample count
            sample_count = None
            if "n_samples" in summary:
                try:
                    sample_count = int(summary["n_samples"])
                except (ValueError, TypeError):
                    pass
            
            # Build URL
            url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={dataset_id}"
            
            # Try to get publication info
            publication_pmid = None
            if "pubmed_id" in summary and summary["pubmed_id"]:
                try:
                    publication_pmid = str(summary["pubmed_id"])
                except (ValueError, TypeError):
                    pass
            
            return DatasetMetadata(
                dataset_id=dataset_id,
                source="geo",
                title=title,
                description=summary_text,
                data_type=summary.get("gds_type", ""),
                organism=organism,
                tissue="",  # GEO summaries don't always include tissue
                cell_types=[],  # Would need to parse from full record
                sample_count=sample_count,
                cell_count=None,  # GEO doesn't track cell counts directly
                publication_pmid=publication_pmid,
                publication_title="",
                abstract="",
                url=url,
            )
        except Exception:
            return None

    async def check_accessibility(self, dataset_id: str) -> AccessibilityInfo:
        """Check dataset accessibility."""
        try:
            # Use GEOparse to get dataset details
            loop = asyncio.get_event_loop()
            gse = await loop.run_in_executor(
                None,
                GEOparse.get_GEO,
                geo=dataset_id,
                destdir=None,  # Don't download, just fetch metadata
                how="brief"  # Faster, just metadata
            )
            
            formats = []
            is_available = False
            
            # Check for supplementary files
            if hasattr(gse, "supplementary_files") and gse.supplementary_files:
                is_available = True
                # Infer formats from file extensions
                for file_url in gse.supplementary_files:
                    if file_url.endswith(".h5ad"):
                        formats.append("h5ad")
                    elif file_url.endswith(".h5"):
                        formats.append("h5")
                    elif file_url.endswith(".csv") or file_url.endswith(".tsv"):
                        formats.append("csv")
                    elif file_url.endswith(".txt"):
                        formats.append("txt")
                    elif "10x" in file_url.lower():
                        formats.append("10x")
            
            # GEO data is generally publicly available
            requires_auth = False
            
            notes = ""
            if gse.metadata.get("type", [""])[0] == "Expression profiling by high throughput sequencing":
                notes = "High-throughput sequencing data available"
            
            return AccessibilityInfo(
                is_available=is_available,
                formats=list(set(formats)),  # Remove duplicates
                requires_auth=requires_auth,
                notes=notes,
            )
        except Exception:
            # If we can't fetch, assume not available
            return AccessibilityInfo(
                is_available=False,
                formats=[],
                requires_auth=False,
                notes="Unable to verify accessibility",
            )
