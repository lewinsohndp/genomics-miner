"""Single Cell Portal data source connector."""

import httpx
from typing import Any

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class SingleCellPortalSource(DataSource):
    """Single Cell Portal data source connector via REST API."""

    def __init__(self):
        """Initialize Single Cell Portal source with API endpoint."""
        self.api_base = "https://singlecell.broadinstitute.org/single_cell/api/v1"
        self.client = httpx.AsyncClient(timeout=30.0)

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search Single Cell Portal for datasets."""
        try:
            # Build search query
            query_params = {
                "page": 1,
                "per_page": 50,
            }
            
            # Add keyword search
            if keywords:
                query_params["q"] = " ".join(keywords)
            
            # Add filters
            filters = {}
            if data_type:
                filters["study_type"] = data_type
            if tissue:
                filters["tissue"] = tissue
            if cell_type:
                filters["cell_type"] = cell_type
            
            if filters:
                query_params["filters"] = filters
            
            # Make API request to search studies
            response = await self.client.get(
                f"{self.api_base}/studies",
                params=query_params,
            )
            response.raise_for_status()
            data = response.json()
            
            studies = data.get("studies", []) or data.get("data", [])
            datasets = []
            
            for study in studies:
                try:
                    dataset = await self._parse_scp_study(study)
                    if dataset:
                        datasets.append(dataset)
                except Exception:
                    continue
            
            return datasets
            
        except Exception:
            # If API call fails, return empty list
            return []

    async def _parse_scp_study(self, study: dict[str, Any]) -> DatasetMetadata | None:
        """Parse Single Cell Portal study into DatasetMetadata."""
        try:
            study_id = study.get("study_id") or study.get("id", "")
            if not study_id:
                return None
            
            title = study.get("study_name") or study.get("name", "")
            description = study.get("description", "")
            
            # Extract metadata
            organism = study.get("organism", "")
            tissue = study.get("tissue", "")
            
            # Extract cell types (may be in metadata)
            cell_types = []
            if "cell_types" in study:
                cell_types = study["cell_types"]
            elif "cell_type" in study:
                cell_types = [study["cell_type"]]
            
            # Extract cell count
            cell_count = None
            if "cell_count" in study:
                try:
                    cell_count = int(study["cell_count"])
                except (ValueError, TypeError):
                    pass
            
            # Build URL
            url = f"https://singlecell.broadinstitute.org/single_cell/study/{study_id}"
            
            # Extract publication info
            publication_pmid = None
            publication_title = ""
            if "publication" in study:
                pub = study["publication"]
                publication_title = pub.get("title", "")
                if "pmid" in pub:
                    publication_pmid = str(pub["pmid"])
            
            return DatasetMetadata(
                dataset_id=str(study_id),
                source="single_cell_portal",
                title=title,
                description=description,
                data_type=study.get("study_type", "scRNA-seq"),
                organism=organism,
                tissue=tissue,
                cell_types=cell_types if isinstance(cell_types, list) else [],
                sample_count=None,
                cell_count=cell_count,
                publication_pmid=publication_pmid,
                publication_title=publication_title,
                abstract="",
                url=url,
            )
        except Exception:
            return None

    async def check_accessibility(self, dataset_id: str) -> AccessibilityInfo:
        """Check dataset accessibility."""
        try:
            # Fetch study details
            response = await self.client.get(
                f"{self.api_base}/studies/{dataset_id}",
            )
            response.raise_for_status()
            study = response.json()
            
            # Check if data files are available
            is_available = False
            formats = []
            
            if "data_files" in study:
                is_available = True
                for file_info in study["data_files"]:
                    file_type = file_info.get("file_type", "")
                    if file_type:
                        formats.append(file_type)
            
            # Single Cell Portal data is generally publicly available
            return AccessibilityInfo(
                is_available=is_available,
                formats=list(set(formats)) if formats else ["h5ad", "matrix"],
                requires_auth=False,
                notes="Available via Single Cell Portal",
            )
        except Exception:
            return AccessibilityInfo(
                is_available=False,
                formats=[],
                requires_auth=False,
                notes="Unable to verify accessibility",
            )
