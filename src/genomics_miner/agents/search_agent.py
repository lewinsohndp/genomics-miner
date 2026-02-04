"""Search agent for orchestrating multi-source dataset search."""

from genomics_miner.agents.llm_provider import LLMProvider
from genomics_miner.config import settings
from genomics_miner.models.dataset import DatasetMetadata


class SearchAgent:
    """Orchestrates multi-source search for genomics datasets."""

    def __init__(self):
        """Initialize search agent with configured LLM."""
        self.llm = LLMProvider(
            provider=settings.search_llm_provider,
            model=settings.search_llm_model,
        )

    async def search(
        self,
        data_type: str,
        tissue: str | None = None,
        cell_type: str | None = None,
        keywords: list[str] | None = None,
    ) -> list[DatasetMetadata]:
        """
        Search for datasets across multiple sources.

        Args:
            data_type: Type of genomics data
            tissue: Optional tissue/organ filter
            cell_type: Optional cell type filter
            keywords: Optional search keywords

        Returns:
            List of datasets from all sources
        """
        # TODO: Implement multi-source search orchestration
        return []
