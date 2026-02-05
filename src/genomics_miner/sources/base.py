"""Abstract base class for data source connectors."""

from abc import ABC, abstractmethod

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata


class DataSource(ABC):
    """Abstract base class for genomics data source connectors."""

    @abstractmethod
    async def search(
        self,
        data_type: str,
        keywords: list[str],
        tissue: str | None = None,
        cell_type: str | None = None,
    ) -> list[DatasetMetadata]:
        """
        Search for datasets matching criteria.

        Args:
            data_type: Type of genomics data (e.g., "scRNA-seq", "ATAC-seq")
            keywords: List of search keywords
            tissue: Optional tissue/organ filter
            cell_type: Optional cell type filter

        Returns:
            List of dataset metadata objects
        """
        pass

    @abstractmethod
    async def check_accessibility(self, dataset_id: str) -> AccessibilityInfo:
        """
        Check if dataset is downloadable and in what formats.

        Args:
            dataset_id: Unique identifier for the dataset

        Returns:
            Accessibility information including availability and formats
        """
        pass
