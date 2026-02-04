"""GEO (Gene Expression Omnibus) data source connector."""

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class GEOSource(DataSource):
    """GEO data source connector using GEOparse and Entrez."""

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search GEO for datasets."""
        # TODO: Implement GEO search
        return []

    async def check_accessibility(self, dataset_id: str) -> AccessibilityInfo:
        """Check dataset accessibility."""
        # TODO: Implement accessibility check
        return AccessibilityInfo(
            is_available=False,
            formats=[],
            requires_auth=False,
            notes="",
        )
