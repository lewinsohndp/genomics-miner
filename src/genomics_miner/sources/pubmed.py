"""PubMed data source connector using Entrez and PaperQA2."""

import asyncio
import re
from typing import Any

from Bio import Entrez

from genomics_miner.config import settings
from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class PubMedSource(DataSource):
    """PubMed/NCBI data source connector.
    
    Uses Entrez to search PubMed for papers, then extracts dataset accessions
    (GEO, SRA, etc.) from the paper metadata and abstracts.
    PaperQA2 integration can be added later for more sophisticated literature search.
    """

    def __init__(self):
        """Initialize PubMed source with NCBI credentials."""
        Entrez.email = settings.ncbi_email
        if settings.ncbi_api_key:
            Entrez.api_key = settings.ncbi_api_key

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search PubMed for papers and extract dataset information."""
        try:
            # Build search query for PubMed
            query_parts = []
            
            # Add data type keywords
            if data_type:
                query_parts.append(f'"{data_type}"[Title/Abstract]')
            
            # Add keywords
            for keyword in keywords:
                query_parts.append(f'"{keyword}"[Title/Abstract]')
            
            # Add tissue filter
            if tissue:
                query_parts.append(f'"{tissue}"[Title/Abstract]')
            
            # Add cell type filter
            if cell_type:
                query_parts.append(f'"{cell_type}"[Title/Abstract]')
            
            # Add filter for papers with data availability
            query_parts.append('("GEO"[All Fields] OR "GSE"[All Fields] OR "SRA"[All Fields] OR "SRP"[All Fields] OR "dataset"[Title/Abstract])')
            
            query = " AND ".join(query_parts) if query_parts else "*"
            
            # Search PubMed
            loop = asyncio.get_event_loop()
            handle = await loop.run_in_executor(
                None,
                lambda: Entrez.esearch(db="pubmed", term=query, retmax=50, retmode="xml")
            )
            
            try:
                record = await loop.run_in_executor(None, Entrez.read, handle)
                handle.close()
                
                pmids = record.get("IdList", [])
                if not pmids:
                    return []
                
                # Fetch summaries for the papers
                handle = await loop.run_in_executor(
                    None,
                    lambda: Entrez.esummary(db="pubmed", id=",".join(pmids))
                )
                
                summaries = await loop.run_in_executor(None, Entrez.read, handle)
                handle.close()
                
                datasets = []
                for summary in summaries:
                    try:
                        # Extract dataset accessions from paper
                        extracted_datasets = await self._extract_datasets_from_paper(summary)
                        datasets.extend(extracted_datasets)
                    except Exception:
                        continue
                
                return datasets
                
            except Exception:
                return []
                
        except Exception:
            return []

    async def _extract_datasets_from_paper(self, summary: dict[str, Any]) -> list[DatasetMetadata]:
        """Extract dataset information from a PubMed paper summary."""
        datasets = []
        
        try:
            pmid = summary.get("Id", "")
            if not pmid:
                return []
            
            title = summary.get("Title", "")
            abstract = summary.get("Abstract", "")
            authors = summary.get("AuthorList", [])
            author_str = ", ".join(authors[:3]) if authors else ""
            
            # Extract GEO accessions (GSE, GDS)
            geo_pattern = r'\b(GSE\d+|GDS\d+)\b'
            geo_matches = re.findall(geo_pattern, abstract + " " + title, re.IGNORECASE)
            
            # Extract SRA accessions (SRP, SRR, etc.)
            sra_pattern = r'\b(SRP\d+|SRR\d+|SRS\d+|SRX\d+)\b'
            sra_matches = re.findall(sra_pattern, abstract + " " + title, re.IGNORECASE)
            
            # Extract ArrayExpress accessions (E-MTAB, E-GEOD)
            ae_pattern = r'\b(E-MTAB-\d+|E-GEOD-\d+)\b'
            ae_matches = re.findall(ae_pattern, abstract + " " + title, re.IGNORECASE)
            
            # Create dataset entries for GEO accessions
            for geo_id in set(geo_matches):
                dataset = DatasetMetadata(
                    dataset_id=geo_id,
                    source="pubmed",
                    title=f"{title} (from PMID:{pmid})",
                    description=f"Dataset referenced in: {title}",
                    data_type="",  # Would need to infer from paper
                    organism="",  # Would need to extract from paper
                    tissue="",  # Would need to extract from paper
                    cell_types=[],  # Would need to extract from paper
                    sample_count=None,
                    cell_count=None,
                    publication_pmid=pmid,
                    publication_title=title,
                    abstract=abstract[:500] if abstract else "",  # Truncate long abstracts
                    url=f"https://www.ncbi.nlm.nih.gov/pubmed/{pmid}",
                )
                datasets.append(dataset)
            
            # Create dataset entries for SRA accessions
            for sra_id in set(sra_matches):
                # Group SRR/SRS/SRX under their SRP parent if available
                if sra_id.startswith("SRP"):
                    dataset = DatasetMetadata(
                        dataset_id=sra_id,
                        source="pubmed",
                        title=f"{title} (from PMID:{pmid})",
                        description=f"SRA dataset referenced in: {title}",
                        data_type="",
                        organism="",
                        tissue="",
                        cell_types=[],
                        sample_count=None,
                        cell_count=None,
                        publication_pmid=pmid,
                        publication_title=title,
                        abstract=abstract[:500] if abstract else "",
                        url=f"https://www.ncbi.nlm.nih.gov/sra?term={sra_id}",
                    )
                    datasets.append(dataset)
            
            # Create dataset entries for ArrayExpress accessions
            for ae_id in set(ae_matches):
                dataset = DatasetMetadata(
                    dataset_id=ae_id,
                    source="pubmed",
                    title=f"{title} (from PMID:{pmid})",
                    description=f"ArrayExpress dataset referenced in: {title}",
                    data_type="",
                    organism="",
                    tissue="",
                    cell_types=[],
                    sample_count=None,
                    cell_count=None,
                    publication_pmid=pmid,
                    publication_title=title,
                    abstract=abstract[:500] if abstract else "",
                    url=f"https://www.ebi.ac.uk/arrayexpress/experiments/{ae_id}",
                )
                datasets.append(dataset)
            
            return datasets
            
        except Exception:
            return []

    async def check_accessibility(self, dataset_id: str) -> AccessibilityInfo:
        """Check dataset accessibility.
        
        For PubMed-sourced datasets, we redirect to the actual data source
        (GEO, SRA, etc.) for accessibility checking.
        """
        # PubMed itself doesn't host datasets, it just references them
        # The actual accessibility should be checked via the source database
        return AccessibilityInfo(
            is_available=True,  # Assume available if referenced in paper
            formats=[],  # Unknown format
            requires_auth=False,
            notes="Dataset referenced in PubMed paper. Check source database for actual availability.",
        )
