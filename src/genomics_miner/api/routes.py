"""API routes for dataset search and ranking."""

from fastapi import APIRouter, HTTPException

from genomics_miner.agents.accessibility_agent import AccessibilityAgent
from genomics_miner.agents.relevance_agent import RelevanceAgent
from genomics_miner.agents.search_agent import SearchAgent
from genomics_miner.models.query import SearchQuery
from genomics_miner.models.result import RankedResult

router = APIRouter()


@router.post("/search", response_model=list[RankedResult])
async def search_datasets(query: SearchQuery) -> list[RankedResult]:
    """
    Search for genomics datasets and rank by relevance.

    Args:
        query: Search query with data type, filters, and research question

    Returns:
        List of ranked results
    """
    try:
        # Stage 1: Search
        search_agent = SearchAgent()
        datasets = await search_agent.search(
            data_type=query.data_type,
            tissue=query.tissue,
            cell_type=query.cell_type,
            keywords=query.keywords,
        )

        if not datasets:
            return []

        # Stage 2: Accessibility screening
        accessibility_agent = AccessibilityAgent()
        accessible_datasets = await accessibility_agent.screen(datasets)

        if not accessible_datasets:
            return []

        # Stage 3: Relevance ranking
        relevance_agent = RelevanceAgent()
        ranked_results = await relevance_agent.rank(
            accessible_datasets,
            query.research_question,
        )

        return ranked_results

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}
