"""Human Cell Atlas data source connector.

Note: The HCA Python package has been deprecated. We'll use the HCA Data Portal API
directly via httpx. See: https://data.humancellatlas.org/apis
"""

import json
import logging
import httpx
from typing import Any

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource

logger = logging.getLogger(__name__)

# Spatial transcriptomics method keywords to exclude when searching for scRNA-seq
SPATIAL_METHOD_KEYWORDS = [
    "visium",
    "slide-seq",
    "slideseq",
    "merfish",
    "seqfish",
    "starmap",
    "hdst",
    "spatial transcriptomics",
    "iss",
    "smfish",
    "osmfish",
    "xenium",
    "cosmx",
    "geo-seq",
    "stereo-seq",
]


class HCASource(DataSource):
    """Human Cell Atlas data source connector using the HCA Data Portal API."""

    def __init__(self):
        """Initialize HCA source with API endpoint."""
        self.api_base = "https://service.azul.data.humancellatlas.org"
        self.catalog = "dcp56"  # Latest HCA catalog version
        self.client = httpx.AsyncClient(timeout=60.0)

    def _is_spatial_method(self, method: str) -> bool:
        """Check if a library construction method is spatial transcriptomics.
        
        Args:
            method: Library construction approach string
            
        Returns:
            True if this is a spatial transcriptomics method
        """
        if not method:
            return False
        method_lower = method.lower()
        return any(spatial in method_lower for spatial in SPATIAL_METHOD_KEYWORDS)

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search Human Cell Atlas for datasets via API.
        
        The HCA Azul API uses GET requests with JSON-encoded filter parameters.
        Filters are structured as: {"field": {"is": ["value1", "value2"]}}
        """
        try:
            # Determine if we should exclude spatial transcriptomics
            exclude_spatial = False
            if data_type:
                data_type_lower = data_type.lower()
                if any(term in data_type_lower for term in ["scrna", "rna-seq", "single-cell rna", "single cell rna"]):
                    exclude_spatial = True
                    logger.debug("Excluding spatial transcriptomics datasets for scRNA-seq search")
            
            # Build search terms for text search
            search_terms = []
            
            # Add keywords
            if keywords:
                search_terms.extend(keywords)
            
            # Add cell type as search term (HCA doesn't have dedicated cell type filter)
            if cell_type:
                # Add common variations of the cell type term
                search_terms.append(cell_type)
                # Also try without "cell" suffix if present
                if cell_type.lower().endswith(" cell"):
                    search_terms.append(cell_type[:-5])
                elif cell_type.lower().endswith(" cells"):
                    search_terms.append(cell_type[:-6])
            
            # Build filters dict for HCA API
            filters: dict[str, Any] = {}
            
            # Add tissue/organ filter if provided
            if tissue:
                # HCA uses specimenOrgan for tissue filtering
                # Try both exact match and partial match approach
                filters["specimenOrgan"] = {"is": [tissue]}
            
            # Build query parameters
            params: dict[str, Any] = {
                "catalog": self.catalog,
                "size": "75",  # Max allowed by HCA API
            }
            
            # Add filters if any
            if filters:
                params["filters"] = json.dumps(filters)
            
            # Make API request using GET
            logger.debug(f"HCA API request: params={params}")
            response = await self.client.get(
                f"{self.api_base}/index/projects",
                params=params,
            )
            response.raise_for_status()
            data = response.json()
            
            hits = data.get("hits", [])
            logger.debug(f"HCA API returned {len(hits)} hits")
            
            datasets = []
            for hit in hits:
                try:
                    dataset = await self._parse_hca_project(hit, search_terms, exclude_spatial)
                    if dataset:
                        datasets.append(dataset)
                except Exception as e:
                    logger.debug(f"Failed to parse HCA project: {e}")
                    continue
            
            # If we got no results with filters, try without filters
            if not datasets and filters:
                logger.debug("No results with filters, trying without organ filter")
                params_no_filter: dict[str, Any] = {
                    "catalog": self.catalog,
                    "size": "75",
                }
                response = await self.client.get(
                    f"{self.api_base}/index/projects",
                    params=params_no_filter,
                )
                response.raise_for_status()
                data = response.json()
                hits = data.get("hits", [])
                
                for hit in hits:
                    try:
                        dataset = await self._parse_hca_project(hit, search_terms, exclude_spatial)
                        if dataset:
                            datasets.append(dataset)
                    except Exception:
                        continue
            
            logger.info(f"HCA search returned {len(datasets)} datasets")
            return datasets
            
        except httpx.HTTPStatusError as e:
            logger.error(f"HCA API HTTP error: {e.response.status_code} - {e.response.text[:200]}")
            return []
        except Exception as e:
            logger.error(f"HCA search error: {e}")
            return []

    async def _parse_hca_project(self, project: dict[str, Any], search_terms: list[str] | None = None, exclude_spatial: bool = False) -> DatasetMetadata | None:
        """Parse HCA project hit into DatasetMetadata.
        
        Args:
            project: Project data from HCA API
            search_terms: Optional list of terms to filter by relevance
            exclude_spatial: If True, exclude spatial transcriptomics datasets
        """
        try:
            project_id = project.get("entryId", "")
            if not project_id:
                return None
            
            # HCA API returns nested arrays, need to flatten
            projects_data = project.get("projects", [{}])
            project_info = projects_data[0] if projects_data else {}
            
            title = ""
            if project_info.get("projectTitle"):
                title = project_info["projectTitle"][0] if isinstance(project_info["projectTitle"], list) else project_info["projectTitle"]
            
            description = ""
            if project_info.get("projectDescription"):
                desc = project_info["projectDescription"]
                description = desc[0] if isinstance(desc, list) else desc
            
            # Extract organism from donorOrganisms
            organism = "Homo sapiens"  # Default for HCA
            donor_organisms = project.get("donorOrganisms", [])
            if donor_organisms:
                genus_species = donor_organisms[0].get("genusSpecies", [])
                if genus_species:
                    organism = genus_species[0] if isinstance(genus_species, list) else genus_species
            
            # Extract tissue from specimens
            tissue = ""
            specimens = project.get("specimens", [])
            if specimens:
                organs = set()
                for spec in specimens:
                    spec_organ = spec.get("organ", [])
                    if spec_organ:
                        if isinstance(spec_organ, list):
                            organs.update(spec_organ)
                        else:
                            organs.add(spec_organ)
                tissue = ", ".join(sorted(organs)) if organs else ""
            
            # Extract cell types from cellSuspensions
            cell_types = []
            cell_suspensions = project.get("cellSuspensions", [])
            if cell_suspensions:
                for cs in cell_suspensions:
                    selected_cell_types = cs.get("selectedCellType", [])
                    if selected_cell_types:
                        if isinstance(selected_cell_types, list):
                            cell_types.extend(selected_cell_types)
                        else:
                            cell_types.append(selected_cell_types)
            cell_types = list(set(cell_types))  # Deduplicate
            
            # Extract cell count
            cell_count = None
            if cell_suspensions:
                total = 0
                for cs in cell_suspensions:
                    total_cells = cs.get("totalCells")
                    if total_cells:
                        try:
                            total += int(total_cells) if not isinstance(total_cells, int) else total_cells
                        except (ValueError, TypeError):
                            pass
                if total > 0:
                    cell_count = total
            
            # Extract data type from protocols
            data_type = "scRNA-seq"  # Default
            is_spatial = False
            protocols = project.get("protocols", [])
            if protocols:
                for proto in protocols:
                    lib_methods = proto.get("libraryConstructionApproach", [])
                    if lib_methods:
                        method = lib_methods[0] if isinstance(lib_methods, list) else lib_methods
                        # Check if this is a spatial method
                        if self._is_spatial_method(method):
                            is_spatial = True
                            data_type = "Spatial Transcriptomics"
                        elif "10x" in method.lower() or "rna" in method.lower():
                            data_type = "scRNA-seq"
                        elif "atac" in method.lower():
                            data_type = "scATAC-seq"
            
            # Filter out spatial transcriptomics if requested
            if exclude_spatial and is_spatial:
                return None
            
            # Build URL
            url = f"https://data.humancellatlas.org/explore/projects/{project_id}"
            
            # Extract publication info if available
            publication_pmid = None
            publication_title = ""
            publications = project_info.get("publications", [])
            if publications:
                pub = publications[0] if isinstance(publications, list) else publications
                if isinstance(pub, dict):
                    pub_title = pub.get("publicationTitle", "")
                    publication_title = pub_title[0] if isinstance(pub_title, list) else pub_title
            
            # Filter by search terms if provided
            if search_terms:
                # Create searchable text from project data
                searchable_text = " ".join([
                    title.lower(),
                    description.lower(),
                    tissue.lower(),
                    " ".join(ct.lower() for ct in cell_types),
                ]).lower()
                
                # Check if any search term matches
                term_found = False
                for term in search_terms:
                    term_lower = term.lower()
                    # Check for the term or variations
                    if term_lower in searchable_text:
                        term_found = True
                        break
                    # Also check singular/plural variations
                    if term_lower.endswith("s") and term_lower[:-1] in searchable_text:
                        term_found = True
                        break
                    if not term_lower.endswith("s") and (term_lower + "s") in searchable_text:
                        term_found = True
                        break
                
                # If no search terms match, skip this project
                if not term_found:
                    return None
            
            return DatasetMetadata(
                dataset_id=project_id,
                source="hca",
                title=title,
                description=description,
                data_type=data_type,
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
        except Exception as e:
            logger.debug(f"Error parsing HCA project {project.get('entryId', 'unknown')}: {e}")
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
