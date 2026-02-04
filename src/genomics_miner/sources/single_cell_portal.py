"""Single Cell Portal data source connector."""

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class SingleCellPortalSource(DataSource):
    """Single Cell Portal data source connector via REST API."""

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search Single Cell Portal for datasets."""
        # TODO: Implement Single Cell Portal search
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
