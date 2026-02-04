"""ArrayExpress data source connector.

Note: ArrayExpress has migrated to BioStudies. We'll use the BioStudies API
to search ArrayExpress datasets.
"""

import httpx
from typing import Any

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class ArrayExpressSource(DataSource):
    """ArrayExpress data source connector via BioStudies REST API."""

    def __init__(self):
        """Initialize ArrayExpress source with API endpoint."""
        self.api_base = "https://www.ebi.ac.uk/biostudies/api/v1"
        self.client = httpx.AsyncClient(timeout=30.0)

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search ArrayExpress for datasets."""
        try:
            # Build search query
            query_parts = []
            
            # Add keywords
            if keywords:
                query_parts.extend(keywords)
            
            # Add data type
            if data_type:
                query_parts.append(data_type)
            
            # Add tissue filter
            if tissue:
                query_parts.append(f"tissue:{tissue}")
            
            # Add cell type filter
            if cell_type:
                query_parts.append(f"cell_type:{cell_type}")
            
            query = " ".join(query_parts) if query_parts else "*"
            
            # Search BioStudies ArrayExpress collection
            params = {
                "query": query,
                "collection": "ArrayExpress",
                "pageSize": 50,
                "page": 1,
            }
            
            response = await self.client.get(
                f"{self.api_base}/search",
                params=params,
            )
            response.raise_for_status()
            data = response.json()
            
            hits = data.get("hits", [])
            datasets = []
            
            for hit in hits:
                try:
                    dataset = await self._parse_arrayexpress_study(hit)
                    if dataset:
                        datasets.append(dataset)
                except Exception:
                    continue
            
            return datasets
            
        except Exception:
            return []

    async def _parse_arrayexpress_study(self, hit: dict[str, Any]) -> DatasetMetadata | None:
        """Parse ArrayExpress study hit into DatasetMetadata."""
        try:
            study_id = hit.get("accno", "")
            if not study_id:
                return None
            
            # Extract title and description from sections
            title = ""
            description = ""
            organism = ""
            tissue = ""
            data_type = ""
            
            if "section" in hit:
                section = hit["section"]
                title = section.get("title", "")
                description = section.get("description", "")
                
                # Extract organism, tissue, and data type from attributes
                if "attributes" in section:
                    for attr in section["attributes"]:
                        attr_name = attr.get("name", "").lower()
                        attr_value = attr.get("value", "")
                        
                        if attr_name in ["organism", "organism name"]:
                            organism = attr_value
                        elif attr_name in ["tissue", "tissue type"]:
                            tissue = attr_value
                        elif attr_name in ["experiment type", "assay type"]:
                            data_type = attr_value
            
            # Build URL
            url = f"https://www.ebi.ac.uk/arrayexpress/experiments/{study_id}"
            
            # Extract publication info
            publication_pmid = None
            publication_title = ""
            if "section" in hit and "links" in hit["section"]:
                for link in hit["section"]["links"]:
                    if link.get("type") == "publication" and "url" in link:
                        # Try to extract PMID from URL
                        url_str = link["url"]
                        if "pubmed" in url_str.lower():
                            # Extract PMID from URL if possible
                            pass
            
            return DatasetMetadata(
                dataset_id=study_id,
                source="arrayexpress",
                title=title or study_id,
                description=description,
                data_type=data_type,
                organism=organism,
                tissue=tissue,
                cell_types=[],  # Would need to parse from metadata
                sample_count=None,
                cell_count=None,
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
            
            # Check for data files
            is_available = False
            formats = []
            
            if "section" in study and "subsections" in study["section"]:
                for subsection in study["section"]["subsections"]:
                    if subsection.get("type") == "File" and "attributes" in subsection:
                        is_available = True
                        for attr in subsection["attributes"]:
                            if attr.get("name") == "type":
                                formats.append(attr.get("value", ""))
            
            return AccessibilityInfo(
                is_available=is_available,
                formats=list(set(formats)) if formats else ["raw", "processed"],
                requires_auth=False,
                notes="Available via ArrayExpress/BioStudies",
            )
        except Exception:
            return AccessibilityInfo(
                is_available=False,
                formats=[],
                requires_auth=False,
                notes="Unable to verify accessibility",
            )
