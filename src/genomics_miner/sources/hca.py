"""Human Cell Atlas data source connector.

Note: The HCA Python package has been deprecated. We'll use the HCA Data Portal API
directly via httpx. See: https://data.humancellatlas.org/apis
"""

import httpx
from typing import Any

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class HCASource(DataSource):
    """Human Cell Atlas data source connector using the HCA Data Portal API."""

    def __init__(self):
        """Initialize HCA source with API endpoint."""
        self.api_base = "https://service.azul.data.humancellatlas.org"
        self.client = httpx.AsyncClient(timeout=30.0)

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search Human Cell Atlas for datasets via API."""
        try:
            # Build query parameters
            filters = {}
            
            # Add data type filter (assay type)
            if data_type:
                assay_map = {
                    "scRNA-seq": "10x 3' v2",
                    "single-cell RNA-seq": "10x 3' v2",
                    "RNA-seq": "10x 3' v2",
                    "ATAC-seq": "10x ATAC-seq",
                }
                assay = assay_map.get(data_type.lower(), data_type.lower())
                filters["protocols.sequencing_protocol.library_construction_method.ontology_label"] = assay
            
            # Add tissue filter
            if tissue:
                filters["samples.organ.ontology_label"] = tissue
            
            # Add cell type filter
            if cell_type:
                filters["cell_suspensions.genus_species.ontology_label"] = cell_type
            
            # Build query with keywords
            query = {
                "size": 50,
                "filters": filters,
            }
            
            # Add keyword search
            if keywords:
                query["query"] = " ".join(keywords)
            
            # Make API request
            response = await self.client.post(
                f"{self.api_base}/index/projects",
                json=query,
            )
            response.raise_for_status()
            data = response.json()
            
            hits = data.get("hits", [])
            datasets = []
            
            for hit in hits:
                try:
                    dataset = await self._parse_hca_project(hit)
                    if dataset:
                        datasets.append(dataset)
                except Exception:
                    continue
            
            return datasets
            
        except Exception:
            return []

    async def _parse_hca_project(self, project: dict[str, Any]) -> DatasetMetadata | None:
        """Parse HCA project hit into DatasetMetadata."""
        try:
            project_id = project.get("entryId", "")
            if not project_id:
                return None
            
            title = project.get("projectTitle", "")
            description = project.get("projectDescription", "")
            
            # Extract organism
            organism = "Homo sapiens"  # HCA focuses on human data
            
            # Extract tissue from samples
            tissue = ""
            if "samples" in project:
                organs = set()
                for sample in project["samples"]:
                    if "organ" in sample and "ontology_label" in sample["organ"]:
                        organs.add(sample["organ"]["ontology_label"])
                tissue = ", ".join(organs) if organs else ""
            
            # Extract cell types
            cell_types = []
            if "cellSuspensions" in project:
                for cs in project["cellSuspensions"]:
                    if "genusSpecies" in cs and "ontology_label" in cs["genusSpecies"]:
                        # This is actually species, not cell type
                        pass
                    # Cell types would be in cell type annotations, which may not be in summary
            
            # Extract cell count
            cell_count = None
            if "cellSuspensions" in project:
                total = sum(
                    cs.get("totalCells", 0)
                    for cs in project["cellSuspensions"]
                    if "totalCells" in cs
                )
                if total > 0:
                    cell_count = total
            
            # Build URL
            url = f"https://data.humancellatlas.org/explore/projects/{project_id}"
            
            # Extract publication info if available
            publication_pmid = None
            publication_title = ""
            if "publications" in project and project["publications"]:
                pub = project["publications"][0]
                publication_title = pub.get("publicationTitle", "")
                # Try to extract PMID from DOI or other identifiers
                if "publicationDoi" in pub:
                    # Could extract PMID from DOI lookup, but skip for now
                    pass
            
            return DatasetMetadata(
                dataset_id=project_id,
                source="hca",
                title=title,
                description=description,
                data_type="scRNA-seq",  # HCA primarily focuses on single-cell
                organism=organism,
                tissue=tissue,
                cell_types=cell_types,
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
            # Fetch project details to check accessibility
            response = await self.client.get(
                f"{self.api_base}/index/projects/{dataset_id}",
            )
            response.raise_for_status()
            
            # HCA data is generally publicly available
            # Data formats: h5ad, loom, matrix files
            return AccessibilityInfo(
                is_available=True,
                formats=["h5ad", "loom", "matrix"],
                requires_auth=False,
                notes="Available via HCA Data Portal",
            )
        except Exception:
            return AccessibilityInfo(
                is_available=False,
                formats=[],
                requires_auth=False,
                notes="Unable to verify accessibility",
            )
