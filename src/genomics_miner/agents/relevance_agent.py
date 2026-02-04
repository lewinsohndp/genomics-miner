"""Relevance ranking agent using literature-informed scoring."""

from genomics_miner.agents.llm_provider import LLMProvider
from genomics_miner.config import settings
from genomics_miner.models.dataset import DatasetMetadata
from genomics_miner.models.result import RankedResult


class RelevanceAgent:
    """Ranks datasets by relevance to research question using literature context."""

    def __init__(self):
        """Initialize relevance agent with configured LLM."""
        self.llm = LLMProvider(
            provider=settings.rank_llm_provider,
            model=settings.rank_llm_model,
        )

    async def rank(
        self, datasets: list[DatasetMetadata], research_question: str
    ) -> list[RankedResult]:
        """
        Rank datasets by relevance to research question.

        Args:
            datasets: List of datasets to rank
            research_question: Research question to evaluate against

        Returns:
            List of ranked results with scores and rationale
        """
        # TODO: Implement literature-informed ranking
        return []
