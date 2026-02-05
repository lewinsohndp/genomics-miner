"""API routes for dataset search and ranking."""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from genomics_miner.agents.accessibility_agent import AccessibilityAgent
from genomics_miner.agents.llm_provider import validate_llm_provider_async
from genomics_miner.agents.relevance_agent import RelevanceAgent
from genomics_miner.agents.search_agent import SearchAgent
from genomics_miner.config import settings
from genomics_miner.models.query import SearchQuery
from genomics_miner.models.result import RankedResult
from genomics_miner.ontology.cell_ontology import CellOntology
from genomics_miner.ontology.uberon import Uberon

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize ontology instances (lazy-loaded on first use)
_cell_ontology: Optional[CellOntology] = None
_uberon: Optional[Uberon] = None


def get_cell_ontology() -> CellOntology:
    """Get or create Cell Ontology instance."""
    global _cell_ontology
    if _cell_ontology is None:
        _cell_ontology = CellOntology()
    return _cell_ontology


def get_uberon() -> Uberon:
    """Get or create UBERON instance."""
    global _uberon
    if _uberon is None:
        _uberon = Uberon()
    return _uberon


# Response models
class SourceInfo(BaseModel):
    """Information about a data source."""

    id: str
    name: str
    enabled: bool
    description: str


class OntologyTerm(BaseModel):
    """Ontology term information."""

    id: str
    name: str
    definition: str


class SearchResponse(BaseModel):
    """Search response with metadata."""

    results: list[RankedResult]
    total_found: int
    total_accessible: int
    total_ranked: int
    errors: list[str] | None = None  # Optional list of error messages


@router.post("/search", response_model=SearchResponse)
async def search_datasets(query: SearchQuery) -> SearchResponse:
    """
    Search for genomics datasets and rank by relevance.

    This endpoint performs a three-stage pipeline:
    1. **Search**: Queries multiple data sources for datasets matching criteria
    2. **Screening**: Filters datasets by accessibility (downloadable, formats available)
    3. **Ranking**: Ranks accessible datasets by relevance to research question

    Args:
        query: Search query with:
            - data_type: Type of genomics data (e.g., "scRNA-seq", "ATAC-seq", "multiome")
            - tissue: Optional tissue/organ filter (UBERON term or free text)
            - cell_type: Optional cell type filter (Cell Ontology term or free text)
            - research_question: Research question to evaluate datasets against
            - keywords: Optional additional search keywords
            - sources: Optional list of source IDs to search (e.g., ["geo", "cellxgene"])

    Returns:
        SearchResponse with ranked results and statistics

    Raises:
        HTTPException: If search fails or invalid query provided
    """
    try:
        logger.info(
            f"Search request: data_type={query.data_type}, "
            f"tissue={query.tissue}, cell_type={query.cell_type}, "
            f"sources={query.sources}"
        )

        # Validate LLM providers before starting
        validation_errors = []
        
        # Validate search LLM provider
        search_valid, search_error = await validate_llm_provider_async(
            settings.search_llm_provider, settings.search_llm_model
        )
        if not search_valid:
            validation_errors.append(f"Search Agent LLM: {search_error}")
        
        # Validate accessibility screener LLM provider
        screen_valid, screen_error = await validate_llm_provider_async(
            settings.screen_llm_provider, settings.screen_llm_model
        )
        if not screen_valid:
            validation_errors.append(f"Accessibility Screener LLM: {screen_error}")
        
        # Validate relevance ranker LLM provider
        rank_valid, rank_error = await validate_llm_provider_async(
            settings.rank_llm_provider, settings.rank_llm_model
        )
        if not rank_valid:
            validation_errors.append(f"Relevance Ranker LLM: {rank_error}")
        
        if validation_errors:
            error_message = "LLM provider configuration errors:\n" + "\n".join(f"  - {err}" for err in validation_errors)
            logger.error(error_message)
            raise HTTPException(
                status_code=503,
                detail=error_message
            )

        # Stage 1: Search
        search_agent = SearchAgent()
        datasets = await search_agent.search(
            data_type=query.data_type,
            tissue=query.tissue,
            cell_type=query.cell_type,
            keywords=query.keywords or [],
        )

        total_found = len(datasets)
        logger.info(f"Found {total_found} datasets from search stage")

        if not datasets:
            return SearchResponse(
                results=[],
                total_found=0,
                total_accessible=0,
                total_ranked=0,
                errors=["No datasets found. This may be due to:\n  - No matching datasets in selected sources\n  - Data source API errors (check logs)\n  - Network connectivity issues"],
            )

        # Stage 2: Accessibility screening
        accessibility_agent = AccessibilityAgent()
        accessible_datasets = await accessibility_agent.screen(datasets)

        total_accessible = len(accessible_datasets)
        logger.info(f"Found {total_accessible} accessible datasets after screening")

        if not accessible_datasets:
            return SearchResponse(
                results=[],
                total_found=total_found,
                total_accessible=0,
                total_ranked=0,
                errors=[f"Found {total_found} datasets but none were accessible. This may indicate:\n  - Data sources require authentication\n  - Data formats are not available\n  - Accessibility checking failed (check logs)"],
            )

        # Stage 3: Relevance ranking
        relevance_agent = RelevanceAgent()
        ranked_results = await relevance_agent.rank(
            accessible_datasets,
            query.research_question,
        )

        total_ranked = len(ranked_results)
        logger.info(f"Ranked {total_ranked} datasets by relevance")

        return SearchResponse(
            results=ranked_results,
            total_found=total_found,
            total_accessible=total_accessible,
            total_ranked=total_ranked,
            errors=None,
        )

    except ValueError as e:
        logger.error(f"Invalid query: {e}")
        raise HTTPException(status_code=400, detail=f"Invalid query: {str(e)}")
    except HTTPException:
        # Re-raise HTTP exceptions (like validation errors)
        raise
    except RuntimeError as e:
        # RuntimeError from search agent or LLM provider
        logger.exception(f"Search failed: {e}")
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception(f"Search failed: {e}")
        error_detail = str(e)
        # Make error messages more user-friendly
        if "not running" in error_detail.lower() or "api key" in error_detail.lower():
            raise HTTPException(
                status_code=503,
                detail=f"Configuration error: {error_detail}\n\nPlease check your .env file and ensure LLM providers are properly configured."
            )
        raise HTTPException(status_code=500, detail=f"Search failed: {error_detail}")


@router.get("/sources", response_model=list[SourceInfo])
async def list_sources() -> list[SourceInfo]:
    """
    List available data sources and their enabled status.

    Returns:
        List of source information including ID, name, enabled status, and description
    """
    sources = [
        SourceInfo(
            id="geo",
            name="GEO (Gene Expression Omnibus)",
            enabled=settings.enable_geo,
            description="NCBI's Gene Expression Omnibus database",
        ),
        SourceInfo(
            id="cellxgene",
            name="CELLxGENE Census",
            enabled=settings.enable_cellxgene,
            description="Chan Zuckerberg Initiative's CELLxGENE Census",
        ),
        SourceInfo(
            id="scp",
            name="Single Cell Portal",
            enabled=settings.enable_scp,
            description="Broad Institute's Single Cell Portal",
        ),
        SourceInfo(
            id="hca",
            name="Human Cell Atlas",
            enabled=settings.enable_hca,
            description="Human Cell Atlas Data Portal",
        ),
        SourceInfo(
            id="arrayexpress",
            name="ArrayExpress",
            enabled=settings.enable_arrayexpress,
            description="EMBL-EBI's ArrayExpress database",
        ),
        SourceInfo(
            id="pubmed",
            name="PubMed",
            enabled=True,  # Always enabled for literature search
            description="PubMed literature database via PaperQA2",
        ),
    ]
    return sources


@router.get("/ontology/cell-types", response_model=list[OntologyTerm])
async def search_cell_types(
    query: str = Query(..., description="Search query for cell type terms"),
    limit: int = Query(10, ge=1, le=50, description="Maximum number of results"),
) -> list[OntologyTerm]:
    """
    Search Cell Ontology terms for autocomplete.

    Searches cell type names, synonyms, and definitions.

    Args:
        query: Search query (case-insensitive)
        limit: Maximum number of results (1-50)

    Returns:
        List of matching Cell Ontology terms
    """
    try:
        cell_ontology = get_cell_ontology()
        terms = cell_ontology.search_terms(query, limit=limit)
        return [
            OntologyTerm(id=term["id"], name=term["name"], definition=term["definition"])
            for term in terms
        ]
    except Exception as e:
        logger.exception(f"Cell ontology search failed: {e}")
        raise HTTPException(
            status_code=500, detail=f"Cell ontology search failed: {str(e)}"
        )


@router.get("/ontology/cell-types/{term_id}", response_model=OntologyTerm)
async def get_cell_type(term_id: str) -> OntologyTerm:
    """
    Get Cell Ontology term by ID.

    Args:
        term_id: Cell Ontology term ID (e.g., "CL:0000236" or "0000236")

    Returns:
        Cell Ontology term information

    Raises:
        HTTPException: If term not found
    """
    try:
        cell_ontology = get_cell_ontology()
        term = cell_ontology.get_term(term_id)
        if term is None:
            raise HTTPException(
                status_code=404, detail=f"Cell type term '{term_id}' not found"
            )
        return OntologyTerm(
            id=term["id"], name=term["name"], definition=term["definition"]
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Failed to get cell type term: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to get cell type term: {str(e)}"
        )


@router.get("/ontology/tissues", response_model=list[OntologyTerm])
async def search_tissues(
    query: str = Query(..., description="Search query for tissue/organ terms"),
    limit: int = Query(10, ge=1, le=50, description="Maximum number of results"),
) -> list[OntologyTerm]:
    """
    Search UBERON tissue/organ terms for autocomplete.

    Searches tissue names, synonyms, and definitions.

    Args:
        query: Search query (case-insensitive)
        limit: Maximum number of results (1-50)

    Returns:
        List of matching UBERON terms
    """
    try:
        uberon = get_uberon()
        terms = uberon.search_terms(query, limit=limit)
        return [
            OntologyTerm(id=term["id"], name=term["name"], definition=term["definition"])
            for term in terms
        ]
    except Exception as e:
        logger.exception(f"UBERON search failed: {e}")
        raise HTTPException(
            status_code=500, detail=f"UBERON search failed: {str(e)}"
        )


@router.get("/ontology/tissues/{term_id}", response_model=OntologyTerm)
async def get_tissue(term_id: str) -> OntologyTerm:
    """
    Get UBERON tissue/organ term by ID.

    Args:
        term_id: UBERON term ID (e.g., "UBERON:0002048" or "0002048")

    Returns:
        UBERON term information

    Raises:
        HTTPException: If term not found
    """
    try:
        uberon = get_uberon()
        term = uberon.get_term(term_id)
        if term is None:
            raise HTTPException(
                status_code=404, detail=f"Tissue term '{term_id}' not found"
            )
        return OntologyTerm(
            id=term["id"], name=term["name"], definition=term["definition"]
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Failed to get tissue term: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to get tissue term: {str(e)}"
        )


@router.get("/health")
async def health_check() -> dict[str, str]:
    """
    Health check endpoint.

    Returns:
        Status information
    """
    return {
        "status": "healthy",
        "version": "0.1.0",
    }
