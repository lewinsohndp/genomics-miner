"""Accessibility screener agent for checking data availability."""

from genomics_miner.agents.llm_provider import LLMProvider
from genomics_miner.config import settings
from genomics_miner.models.dataset import DatasetMetadata


class AccessibilityAgent:
    """Screens datasets for data availability and accessibility."""

    def __init__(self):
        """Initialize accessibility agent with configured LLM."""
        self.llm = LLMProvider(
            provider=settings.screen_llm_provider,
            model=settings.screen_llm_model,
        )

    async def screen(self, datasets: list[DatasetMetadata]) -> list[DatasetMetadata]:
        """
        Screen datasets for accessibility.

        Args:
            datasets: List of datasets to screen

        Returns:
            List of accessible datasets
        """
        # TODO: Implement accessibility screening
        return datasets
