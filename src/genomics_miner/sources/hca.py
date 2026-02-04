"""Human Cell Atlas data source connector.

Note: The HCA Python package has been deprecated. We'll use the HCA Data Portal API
directly via httpx. See: https://data.humancellatlas.org/apis
"""

import httpx

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class HCASource(DataSource):
    """Human Cell Atlas data source connector using the HCA Data Portal API."""

    def __init__(self):
        """Initialize HCA source with API endpoint."""
        self.api_base = "https://service.azul.data.humancellatlas.org"

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search Human Cell Atlas for datasets via API."""
        # TODO: Implement HCA Data Portal API search
        # See: https://data.humancellatlas.org/apis
        return []

    async def check_accessibility(self, dataset_id: str) -> AccessibilityInfo:
        """Check dataset accessibility."""
        # TODO: Implement accessibility check via API
        return AccessibilityInfo(
            is_available=False,
            formats=[],
            requires_auth=False,
            notes="",
        )
