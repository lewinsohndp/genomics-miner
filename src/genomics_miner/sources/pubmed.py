"""PubMed data source connector using Entrez and PaperQA2."""

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources.base import DataSource


class PubMedSource(DataSource):
    """PubMed/NCBI data source connector."""

    async def search(
        self, data_type: str, keywords: list[str], tissue: str | None = None, cell_type: str | None = None
    ) -> list[DatasetMetadata]:
        """Search PubMed for datasets."""
        # TODO: Implement PubMed search with PaperQA2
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
