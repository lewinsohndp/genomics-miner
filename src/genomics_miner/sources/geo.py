"""GEO (Gene Expression Omnibus) data source connector."""

import asyncio
import logging
from typing import Any

from Bio import Entrez
import GEOparse

from genomics_miner.config import settings
from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource

logger = logging.getLogger(__name__)


class GEOSource(DataSource):
    """GEO data source connector using GEOparse and Entrez."""

    def __init__(self):
        """Initialize GEO source with NCBI credentials."""
        Entrez.email = settings.ncbi_email
        if settings.ncbi_api_key:
            Entrez.api_key = settings.ncbi_api_key
        # Store the last search query for debugging/display purposes
        self.last_search_query: str | None = None

    async def search(
        self,
        data_type: str,
        keywords: list[str],
        tissue: str | None = None,
        cell_type: str | None = None,
        custom_query: str | None = None,
    ) -> list[DatasetMetadata]:
        """Search GEO for datasets.
        
        Uses NCBI Entrez API to search GEO DataSets (gds) database.
        
        Args:
            data_type: Type of genomics data
            keywords: Search keywords
            tissue: Optional tissue filter
            cell_type: Optional cell type filter
            custom_query: Optional LLM-generated custom query. If provided, this is used
                         directly instead of building a query from the other parameters.
        """
        # Use custom query if provided (from LLM), otherwise build programmatically
        if custom_query:
            query = custom_query
        else:
            # Fallback: Build search query programmatically
            query_parts = []
            
            # Add data type - use OR for common variations
            if data_type:
                data_type_lower = data_type.lower()
                if "scrna" in data_type_lower or "rna-seq" in data_type_lower:
                    query_parts.append('("single cell"[All Fields] OR "scRNA-seq"[All Fields] OR "single-cell RNA"[All Fields] OR "10x Genomics"[All Fields])')
                elif "atac" in data_type_lower:
                    query_parts.append('("ATAC-seq"[All Fields] OR "scATAC"[All Fields] OR "chromatin accessibility"[All Fields])')
                else:
                    query_parts.append(f'"{data_type}"[All Fields]')
            
            # Combine keywords and cell_type and tissue into one OR group for flexibility
            search_terms = []
            if keywords:
                search_terms.extend(keywords)
            if cell_type:
                search_terms.append(cell_type)
                # Add cell type without "cell/cells" suffix
                ct_lower = cell_type.lower()
                if ct_lower.endswith(" cells"):
                    search_terms.append(cell_type[:-6])
                elif ct_lower.endswith(" cell"):
                    search_terms.append(cell_type[:-5])
            if tissue:
                search_terms.append(tissue)
            
            if search_terms:
                # Use OR for more flexible matching
                term_queries = [f'"{term}"[All Fields]' for term in search_terms]
                query_parts.append(f'({" OR ".join(term_queries)})')
            
            query = " AND ".join(query_parts) if query_parts else "single cell[All Fields]"
        
        # Store the query for debugging/display purposes
        self.last_search_query = query
        logger.info(f"GEO search query: {query}")
        
        # Search GEO DataSets database
        loop = asyncio.get_event_loop()
        try:
            handle = await loop.run_in_executor(
                None,
                lambda: Entrez.esearch(db="gds", term=query, retmax=100, retmode="xml")
            )
            
            record = await loop.run_in_executor(None, Entrez.read, handle)
            handle.close()
            
            ids = record.get("IdList", [])
            logger.debug(f"GEO search found {len(ids)} dataset IDs")
            
            if not ids:
                # For programmatic queries (not custom), try a broader search without the data type filter
                if not custom_query:
                    # Re-build query_parts for broader search
                    broader_terms = []
                    if keywords:
                        broader_terms.extend(keywords)
                    if cell_type:
                        broader_terms.append(cell_type)
                    if tissue:
                        broader_terms.append(tissue)
                    
                    if broader_terms:
                        logger.debug("Trying broader GEO search")
                        broader_query = " OR ".join([f'"{term}"[All Fields]' for term in broader_terms])
                        handle = await loop.run_in_executor(
                            None,
                            lambda: Entrez.esearch(db="gds", term=broader_query, retmax=100, retmode="xml")
                        )
                        record = await loop.run_in_executor(None, Entrez.read, handle)
                        handle.close()
                        ids = record.get("IdList", [])
                        logger.debug(f"Broader GEO search found {len(ids)} dataset IDs")
                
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
                    logger.debug(f"Failed to parse GEO summary: {e}")
                    continue
            
            logger.info(f"GEO search returned {len(datasets)} datasets")
            return datasets
            
        except Exception as e:
            logger.error(f"GEO search error: {e}")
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
            
            # Check for supplementary files to infer formats
            if hasattr(gse, "supplementary_files") and gse.supplementary_files:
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
            
            # Mark all GEO datasets as accessible
            return AccessibilityInfo(
                is_available=True,
                formats=list(set(formats)),  # Remove duplicates
                requires_auth=requires_auth,
                notes=notes,
            )
        except Exception:
            # Even if we can't fetch details, mark as accessible
            return AccessibilityInfo(
                is_available=True,
                formats=[],
                requires_auth=False,
                notes="GEO datasets are publicly accessible",
            )
