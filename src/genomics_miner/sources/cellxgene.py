"""CELLxGENE Census data source connector."""

import asyncio
import logging
from typing import Any

import cellxgene_census

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource

logger = logging.getLogger(__name__)

# Spatial transcriptomics assay types to exclude when searching for scRNA-seq
SPATIAL_ASSAY_KEYWORDS = [
    "visium",
    "slide-seq",
    "slideseq",
    "merfish",
    "seqfish",
    "starmap",
    "hdst",
    "spatial transcriptomics",
    "iss",  # in situ sequencing
    "smfish",
    "osmfish",
    "10x visium",
    "xenium",
    "cosmx",
    "geo-seq",
    "stereo-seq",
]


class CELLxGENESource(DataSource):
    """CELLxGENE Census data source connector."""

    def __init__(self):
        """Initialize CELLxGENE source."""
        self._census = None

    async def _get_census(self):
        """Get or open census connection."""
        if self._census is None:
            loop = asyncio.get_event_loop()
            self._census = await loop.run_in_executor(None, cellxgene_census.open_soma)
        return self._census

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search CELLxGENE Census for datasets.
        
        Note: CELLxGENE Census stores all datasets in a unified format.
        We query the datasets table and then filter by search criteria.
        """
        try:
            census = await self._get_census()
            
            # Query all datasets first (the datasets table is small)
            # Don't apply SOMA filters as they have specific syntax requirements
            loop = asyncio.get_event_loop()
            
            logger.debug("Querying CELLxGENE Census datasets table")
            datasets_df = await loop.run_in_executor(
                None,
                lambda: census["census_info"]["datasets"]
                .read()
                .concat()
                .to_pandas()
            )
            
            if datasets_df.empty:
                logger.warning("CELLxGENE Census returned empty datasets table")
                return []
            
            logger.debug(f"CELLxGENE Census has {len(datasets_df)} datasets total")
            
            # Determine if we should exclude spatial transcriptomics
            # Exclude spatial when searching for scRNA-seq or single-cell RNA
            exclude_spatial = False
            if data_type:
                data_type_lower = data_type.lower()
                if any(term in data_type_lower for term in ["scrna", "rna-seq", "single-cell rna", "single cell rna"]):
                    exclude_spatial = True
                    logger.debug("Excluding spatial transcriptomics datasets for scRNA-seq search")
            
            # Build search terms for filtering
            search_terms = []
            if keywords:
                search_terms.extend([k.lower() for k in keywords])
            if tissue:
                search_terms.append(tissue.lower())
            if cell_type:
                search_terms.append(cell_type.lower())
                # Add variations
                ct_lower = cell_type.lower()
                if ct_lower.endswith(" cell"):
                    search_terms.append(ct_lower[:-5])
                elif ct_lower.endswith(" cells"):
                    search_terms.append(ct_lower[:-6])
                elif not ct_lower.endswith("s"):
                    search_terms.append(ct_lower + "s")
            
            # Parse and filter datasets
            datasets = []
            for _, row in datasets_df.iterrows():
                try:
                    dataset = await self._parse_census_dataset(row, search_terms, exclude_spatial)
                    if dataset:
                        datasets.append(dataset)
                except Exception as e:
                    logger.debug(f"Failed to parse CELLxGENE dataset: {e}")
                    continue
            
            logger.info(f"CELLxGENE search returned {len(datasets)} datasets matching criteria")
            return datasets
            
        except Exception as e:
            logger.error(f"CELLxGENE search error: {e}")
            return []

    def _is_spatial_assay(self, assay: str) -> bool:
        """Check if an assay type is spatial transcriptomics.
        
        Args:
            assay: Assay type string
            
        Returns:
            True if this is a spatial transcriptomics assay
        """
        if not assay:
            return False
        assay_lower = assay.lower()
        return any(spatial in assay_lower for spatial in SPATIAL_ASSAY_KEYWORDS)

    async def _parse_census_dataset(
        self, row: Any, search_terms: list[str] | None = None, exclude_spatial: bool = False
    ) -> DatasetMetadata | None:
        """Parse census dataset row into DatasetMetadata.
        
        Args:
            row: Row from CELLxGENE Census datasets table
            search_terms: Optional list of lowercase search terms to filter by
            exclude_spatial: If True, exclude spatial transcriptomics datasets
        """
        try:
            # Get dataset_id - handle both dict-like and pandas Series
            if hasattr(row, 'get'):
                dataset_id = row.get("dataset_id", "")
            else:
                dataset_id = row["dataset_id"] if "dataset_id" in row.index else ""
            
            if not dataset_id:
                return None
            
            # Extract fields
            def get_field(name: str, default: Any = "") -> Any:
                if hasattr(row, 'get'):
                    return row.get(name, default)
                return row[name] if name in row.index else default
            
            title = str(get_field("dataset_title", ""))
            collection_id = str(get_field("collection_id", ""))
            collection_name = str(get_field("collection_name", ""))
            
            cell_count = None
            total_cell_count = get_field("dataset_total_cell_count")
            if total_cell_count is not None:
                try:
                    cell_count = int(total_cell_count)
                except (ValueError, TypeError):
                    pass
            
            # Build URL - use collection_id if available
            if collection_id:
                url = f"https://cellxgene.cziscience.com/collections/{collection_id}"
            else:
                url = "https://cellxgene.cziscience.com/"
            
            # Get organism
            organism = "Homo sapiens"  # Default
            
            # Get assay/data type
            assay = str(get_field("assay", ""))
            data_type = assay if assay else "scRNA-seq"
            
            # Filter out spatial transcriptomics if requested
            if exclude_spatial and self._is_spatial_assay(assay):
                return None
            
            # Get tissue if available in metadata
            tissue = str(get_field("tissue", ""))
            
            # Get cell types if available
            cell_types_raw = get_field("cell_type", [])
            cell_types = []
            if cell_types_raw:
                if isinstance(cell_types_raw, str):
                    cell_types = [cell_types_raw]
                elif isinstance(cell_types_raw, list):
                    cell_types = cell_types_raw
            
            description = f"Dataset from {collection_name}" if collection_name else "CELLxGENE Census dataset"
            
            # Filter by search terms if provided
            if search_terms:
                searchable_text = " ".join([
                    title.lower(),
                    description.lower(),
                    collection_name.lower(),
                    tissue.lower(),
                    " ".join(str(ct).lower() for ct in cell_types),
                    assay.lower(),
                ])
                
                # Check if any search term matches
                term_found = False
                for term in search_terms:
                    if term in searchable_text:
                        term_found = True
                        break
                
                # If user didn't specify search terms, return all datasets
                # But if they did, filter
                if search_terms and not term_found:
                    return None
            
            return DatasetMetadata(
                dataset_id=dataset_id,
                source="cellxgene",
                title=title,
                description=description,
                data_type=data_type,
                organism=organism,
                tissue=tissue,
                cell_types=cell_types,
                sample_count=None,
                cell_count=cell_count,
                publication_pmid=None,
                publication_title="",
                abstract="",
                url=url,
            )
        except Exception as e:
            logger.debug(f"Error parsing CELLxGENE dataset: {e}")
            return None

    async def check_accessibility(self, dataset_id: str) -> AccessibilityInfo:
        """Check dataset accessibility."""
        # CELLxGENE Census data is always available via the API
        # Data can be downloaded in h5ad format
        return AccessibilityInfo(
            is_available=True,
            formats=["h5ad", "soma"],  # SOMA format via census API, h5ad via download
            requires_auth=False,
            notes="Available via CELLxGENE Census API or downloadable from portal",
        )
