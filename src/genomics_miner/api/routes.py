"""API routes for dataset search and ranking."""

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from genomics_miner.agents.accessibility_agent import AccessibilityAgent
from genomics_miner.agents.llm_provider import validate_llm_provider_async
from genomics_miner.agents.relevance_agent import RelevanceAgent
from genomics_miner.agents.search_agent import SearchAgent
from genomics_miner.api.progress import ProgressTracker, cleanup_progress, get_progress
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
    search_id: Optional[str] = None  # Progress tracking ID


class ProgressResponse(BaseModel):
    """Progress response."""

    stage: str
    message: str
    progress: float
    details: dict[str, Any]
    elapsed_seconds: float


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
    progress = ProgressTracker()
    search_id = progress.search_id
    
    try:
        logger.info(
            f"Search request: data_type={query.data_type}, "
            f"tissue={query.tissue}, cell_type={query.cell_type}, "
            f"sources={query.sources}"
        )

        progress.update("validating", "Validating LLM providers...", 5.0)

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
            progress.error(error_message)
            raise HTTPException(
                status_code=503,
                detail=error_message
            )

        # Stage 1: Search
        progress.update(
            "searching",
            "Searching data sources for matching datasets...",
            15.0,
            {"stage": "search", "sources": query.sources or "all"},
        )
        
        search_agent = SearchAgent()
        datasets = await search_agent.search(
            data_type=query.data_type,
            tissue=query.tissue,
            cell_type=query.cell_type,
            keywords=query.keywords or [],
            research_question=query.research_question,
            source_list=query.sources,
        )

        total_found = len(datasets)
        logger.info(f"Found {total_found} datasets from search stage")
        
        progress.update(
            "searching",
            f"Found {total_found} datasets from search stage",
            30.0,
            {"total_found": total_found},
        )

        if not datasets:
            progress.complete("No datasets found")
            return SearchResponse(
                results=[],
                total_found=0,
                total_accessible=0,
                total_ranked=0,
                errors=["No datasets found. This may be due to:\n  - No matching datasets in selected sources\n  - Data source API errors (check logs)\n  - Network connectivity issues"],
                search_id=search_id,
            )

        # Stage 2: Accessibility screening
        progress.update(
            "screening",
            f"Screening {total_found} datasets for accessibility...",
            40.0,
            {"stage": "screening", "datasets_to_check": total_found},
        )
        
        accessibility_agent = AccessibilityAgent()
        accessible_datasets = await accessibility_agent.screen(datasets)

        total_accessible = len(accessible_datasets)
        logger.info(f"Found {total_accessible} accessible datasets after screening")
        
        progress.update(
            "screening",
            f"Found {total_accessible} accessible datasets",
            60.0,
            {"total_accessible": total_accessible},
        )

        if not accessible_datasets:
            progress.complete("No accessible datasets found")
            return SearchResponse(
                results=[],
                total_found=total_found,
                total_accessible=0,
                total_ranked=0,
                errors=[f"Found {total_found} datasets but none were accessible. This may indicate:\n  - Data sources require authentication\n  - Data formats are not available\n  - Accessibility checking failed (check logs)"],
                search_id=search_id,
            )

        # Stage 3: Relevance ranking
        progress.update(
            "ranking",
            f"Ranking {total_accessible} datasets by relevance...",
            70.0,
            {"stage": "ranking", "datasets_to_rank": total_accessible},
        )
        
        relevance_agent = RelevanceAgent()
        ranked_results = await relevance_agent.rank(
            accessible_datasets,
            query.research_question,
        )

        total_ranked = len(ranked_results)
        logger.info(f"Ranked {total_ranked} datasets by relevance")
        
        progress.complete(f"Ranked {total_ranked} datasets by relevance")

        return SearchResponse(
            results=ranked_results,
            total_found=total_found,
            total_accessible=total_accessible,
            total_ranked=total_ranked,
            errors=None,
            search_id=search_id,
        )

    except ValueError as e:
        logger.error(f"Invalid query: {e}")
        progress.error(f"Invalid query: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid query: {str(e)}")
    except HTTPException:
        # Re-raise HTTP exceptions (like validation errors)
        raise
    except RuntimeError as e:
        # RuntimeError from search agent or LLM provider
        logger.exception(f"Search failed: {e}")
        progress.error(str(e))
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception(f"Search failed: {e}")
        error_detail = str(e)
        progress.error(error_detail)
        # Make error messages more user-friendly
        if "not running" in error_detail.lower() or "api key" in error_detail.lower():
            raise HTTPException(
                status_code=503,
                detail=f"Configuration error: {error_detail}\n\nPlease check your .env file and ensure LLM providers are properly configured."
            )
        raise HTTPException(status_code=500, detail=f"Search failed: {error_detail}")


@router.get("/search/{search_id}/progress", response_model=ProgressResponse)
async def get_search_progress(search_id: str) -> ProgressResponse:
    """
    Get progress for a search operation.
    
    Args:
        search_id: Search ID from search response
        
    Returns:
        Progress information including stage, message, and progress percentage
    """
    progress_data = get_progress(search_id)
    if progress_data is None:
        raise HTTPException(status_code=404, detail="Search progress not found")
    
    return ProgressResponse(**progress_data)


@router.post("/search/stream")
async def search_datasets_stream(query: SearchQuery):
    """
    Search for genomics datasets with streaming progress updates.
    
    Returns Server-Sent Events (SSE) with progress updates and final results.
    Each event is a JSON object with type: "progress", "error", or "result".
    """
    
    async def generate_events() -> AsyncGenerator[str, None]:
        """Generate SSE events for the search process."""
        
        def send_event(event_type: str, data: dict) -> str:
            """Format an SSE event."""
            event_data = {"type": event_type, **data}
            return f"data: {json.dumps(event_data)}\n\n"
        
        try:
            # Validate LLM providers
            yield send_event("progress", {
                "stage": "validating",
                "message": "Validating LLM providers...",
            })
            
            validation_errors = []
            search_valid, search_error = await validate_llm_provider_async(
                settings.search_llm_provider, settings.search_llm_model
            )
            if not search_valid:
                validation_errors.append(f"Search Agent: {search_error}")
            
            screen_valid, screen_error = await validate_llm_provider_async(
                settings.screen_llm_provider, settings.screen_llm_model
            )
            if not screen_valid:
                validation_errors.append(f"Screener: {screen_error}")
            
            rank_valid, rank_error = await validate_llm_provider_async(
                settings.rank_llm_provider, settings.rank_llm_model
            )
            if not rank_valid:
                validation_errors.append(f"Ranker: {rank_error}")
            
            if validation_errors:
                yield send_event("error", {
                    "message": "LLM provider errors:\n" + "\n".join(validation_errors)
                })
                return
            
            # Stage 1: Search sources individually for progress
            search_agent = SearchAgent()
            
            # Determine which sources to query
            if query.sources:
                sources_to_query = {k: v for k, v in search_agent.sources.items() if k in query.sources}
            else:
                sources_to_query = search_agent.sources
            
            source_names = list(sources_to_query.keys())
            total_sources = len(source_names)
            all_datasets = []
            
            # Track search queries for each source
            source_search_queries = {}
            
            # Generate LLM query for GEO if it's in the sources
            geo_custom_query = None
            if "geo" in sources_to_query:
                try:
                    geo_custom_query = await search_agent._generate_geo_query(
                        data_type=query.data_type,
                        tissue=query.tissue,
                        cell_type=query.cell_type,
                        keywords=query.keywords or [],
                        research_question=query.research_question,
                    )
                    logger.info(f"LLM-generated GEO query: {geo_custom_query}")
                except Exception as e:
                    logger.warning(f"Failed to generate LLM GEO query: {e}")
            
            # Search each source and report progress
            for i, source_name in enumerate(source_names):
                yield send_event("progress", {
                    "stage": "searching",
                    "current": source_name,
                    "completed": i,
                    "total": total_sources,
                })
                
                source = sources_to_query[source_name]
                try:
                    # Build keywords with cell type and tissue variations
                    keywords = list(query.keywords) if query.keywords else []
                    if query.cell_type:
                        keywords.append(query.cell_type)
                    if query.tissue:
                        keywords.append(query.tissue)
                    
                    # For GEO, use the LLM-generated custom query
                    if source_name == "geo" and geo_custom_query:
                        results = await source.search(
                            data_type=query.data_type,
                            keywords=keywords,
                            tissue=query.tissue,
                            cell_type=query.cell_type,
                            custom_query=geo_custom_query,
                        )
                    else:
                        results = await source.search(
                            data_type=query.data_type,
                            keywords=keywords,
                            tissue=query.tissue,
                            cell_type=query.cell_type,
                        )
                    all_datasets.extend(results)
                    
                    # Capture search query if available (currently only GEO)
                    if hasattr(source, 'last_search_query') and source.last_search_query:
                        source_search_queries[source_name] = source.last_search_query
                except Exception as e:
                    logger.warning(f"Source {source_name} failed: {e}")
            
            # Deduplicate datasets
            seen_ids = set()
            datasets = []
            for d in all_datasets:
                if d.dataset_id not in seen_ids:
                    seen_ids.add(d.dataset_id)
                    datasets.append(d)
            
            total_found = len(datasets)
            
            yield send_event("progress", {
                "stage": "searching",
                "current": None,
                "completed": total_sources,
                "total": total_sources,
                "datasets_found": total_found,
                "search_queries": source_search_queries,
            })
            
            if not datasets:
                yield send_event("result", {
                    "results": [],
                    "total_found": 0,
                    "total_accessible": 0,
                    "total_ranked": 0,
                    "message": "No datasets found matching your criteria",
                })
                return
            
            # Stage 2: Check accessibility one by one
            from genomics_miner.models.dataset import AccessibilityInfo
            
            accessible_datasets = []
            accessibility_agent = AccessibilityAgent()
            
            for i, dataset in enumerate(datasets):
                yield send_event("progress", {
                    "stage": "screening",
                    "current": dataset.dataset_id,
                    "completed": i,
                    "total": total_found,
                })
                
                try:
                    # Check accessibility for this dataset
                    result = await accessibility_agent._check_dataset_accessibility(dataset)
                    if result and result.is_available:
                        dataset.accessibility = result
                        accessible_datasets.append(dataset)
                except Exception as e:
                    logger.warning(f"Accessibility check failed for {dataset.dataset_id}: {e}")
            
            total_accessible = len(accessible_datasets)
            
            yield send_event("progress", {
                "stage": "screening",
                "current": None,
                "completed": total_found,
                "total": total_found,
                "accessible": total_accessible,
            })
            
            if not accessible_datasets:
                yield send_event("result", {
                    "results": [],
                    "total_found": total_found,
                    "total_accessible": 0,
                    "total_ranked": 0,
                    "message": f"Found {total_found} datasets but none were accessible",
                })
                return
            
            # Stage 3: Rank datasets in batches
            relevance_agent = RelevanceAgent()
            
            # First, get literature context (one call)
            yield send_event("progress", {
                "stage": "ranking",
                "current": "literature",
                "completed": 0,
                "total": total_accessible,
            })
            
            literature_context = await relevance_agent._query_literature_context(query.research_question)
            
            # Then score in batches of 10
            batch_size = 10
            all_results = []
            
            for i in range(0, total_accessible, batch_size):
                batch = accessible_datasets[i:i + batch_size]
                batch_end = min(i + batch_size, total_accessible)
                
                yield send_event("progress", {
                    "stage": "ranking",
                    "current": f"batch {i//batch_size + 1}",
                    "completed": i,
                    "total": total_accessible,
                })
                
                try:
                    batch_scores = await relevance_agent._score_datasets_batch(
                        batch, query.research_question, literature_context
                    )
                    
                    for dataset, (score, rationale, cited_pmids) in zip(batch, batch_scores):
                        all_results.append(RankedResult(
                            dataset=dataset,
                            relevance_score=score,
                            ranking_rationale=rationale,
                            cited_papers=cited_pmids,
                        ))
                except Exception as e:
                    logger.warning(f"Batch ranking failed: {e}")
                    for dataset in batch:
                        all_results.append(RankedResult(
                            dataset=dataset,
                            relevance_score=0.0,
                            ranking_rationale=f"Error: {e}",
                            cited_papers=[],
                        ))
            
            # Sort by score
            all_results.sort(key=lambda x: x.relevance_score, reverse=True)
            total_ranked = len(all_results)
            
            yield send_event("progress", {
                "stage": "ranking",
                "current": None,
                "completed": total_ranked,
                "total": total_accessible,
            })
            
            # Convert results to dict for JSON serialization
            results_data = [
                {
                    "dataset": r.dataset.model_dump(),
                    "relevance_score": r.relevance_score,
                    "ranking_rationale": r.ranking_rationale,
                    "cited_papers": r.cited_papers,
                }
                for r in all_results
            ]
            
            yield send_event("result", {
                "results": results_data,
                "total_found": total_found,
                "total_accessible": total_accessible,
                "total_ranked": total_ranked,
            })
            
        except Exception as e:
            logger.exception(f"Stream search failed: {e}")
            yield send_event("error", {"message": str(e)})
    
    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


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
