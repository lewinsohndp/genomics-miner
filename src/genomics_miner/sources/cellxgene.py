"""CELLxGENE Census data source connector."""

import asyncio
from typing import Any

import cellxgene_census

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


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
        """Search CELLxGENE Census for datasets."""
        try:
            census = await self._get_census()
            
            # Build filter query for datasets
            filter_parts = []
            
            # Filter by data type (assay)
            if data_type:
                # Map common data type names to CELLxGENE assay types
                assay_map = {
                    "scRNA-seq": "rna",
                    "single-cell RNA-seq": "rna",
                    "RNA-seq": "rna",
                    "ATAC-seq": "atac",
                    "multiome": "multiome",
                }
                assay = assay_map.get(data_type.lower(), data_type.lower())
                filter_parts.append(f'assay == "{assay}"')
            
            # Add keyword filters (search in dataset title/description)
            if keywords:
                keyword_filter = " OR ".join([f'contains(dataset_title, "{kw}")' for kw in keywords])
                filter_parts.append(f"({keyword_filter})")
            
            # Build value filter string
            value_filter = " AND ".join(filter_parts) if filter_parts else None
            
            # Query datasets table
            loop = asyncio.get_event_loop()
            datasets_df = await loop.run_in_executor(
                None,
                lambda: census["census_info"]["datasets"]
                .read(value_filter=value_filter)
                .concat()
                .to_pandas()
            )
            
            if datasets_df.empty:
                return []
            
            # Further filter by tissue/cell_type if needed
            # Note: These filters would need to be applied to the obs table, not datasets table
            # For now, we'll return datasets and let the search agent handle filtering
            
            datasets = []
            for _, row in datasets_df.iterrows():
                try:
                    dataset = await self._parse_census_dataset(row, tissue, cell_type)
                    if dataset:
                        datasets.append(dataset)
                except Exception:
                    continue
            
            return datasets
            
        except Exception:
            return []

    async def _parse_census_dataset(
        self, row: Any, tissue: str | None = None, cell_type: str | None = None
    ) -> DatasetMetadata | None:
        """Parse census dataset row into DatasetMetadata."""
        try:
            dataset_id = row.get("dataset_id", "")
            if not dataset_id:
                return None
            
            title = row.get("dataset_title", "")
            collection = row.get("collection_name", "")
            cell_count = None
            if "dataset_total_cell_count" in row:
                try:
                    cell_count = int(row["dataset_total_cell_count"])
                except (ValueError, TypeError):
                    pass
            
            # Build URL
            url = f"https://cellxgene.cziscience.com/collections/{collection}/datasets/{dataset_id}"
            
            # Get organism (default to human for CELLxGENE)
            organism = "Homo sapiens"
            
            # Extract tissue and cell types from metadata if available
            # Note: This would require querying the obs table, which is expensive
            # For now, we'll leave these empty and let the search agent handle it
            
            return DatasetMetadata(
                dataset_id=dataset_id,
                source="cellxgene",
                title=title,
                description=f"Dataset from {collection} collection",
                data_type=row.get("assay", ""),
                organism=organism,
                tissue="",  # Would need to query obs table
                cell_types=[],  # Would need to query obs table
                sample_count=None,  # CELLxGENE doesn't track sample counts
                cell_count=cell_count,
                publication_pmid=None,
                publication_title="",
                abstract="",
                url=url,
            )
        except Exception:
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
