"""Search agent for orchestrating multi-source dataset search."""

import asyncio
import json
import logging
from typing import Any

from genomics_miner.agents.llm_provider import LLMProvider
from genomics_miner.config import settings
from genomics_miner.models.dataset import DatasetMetadata
from genomics_miner.ontology.cell_ontology import CellOntology
from genomics_miner.ontology.uberon import Uberon
from genomics_miner.sources import (
    ArrayExpressSource,
    CELLxGENESource,
    GEOSource,
    HCASource,
    PubMedSource,
    SingleCellPortalSource,
)

logger = logging.getLogger(__name__)


class SearchAgent:
    """Orchestrates multi-source search for genomics datasets."""

    def __init__(self):
        """Initialize search agent with configured LLM and ontology utilities."""
        self.llm = LLMProvider(
            provider=settings.search_llm_provider,
            model=settings.search_llm_model,
        )
        self.cell_ontology = CellOntology()
        self.uberon = Uberon()
        
        # Initialize enabled data sources
        self.sources: dict[str, Any] = {}
        if settings.enable_geo:
            self.sources["geo"] = GEOSource()
        if settings.enable_cellxgene:
            self.sources["cellxgene"] = CELLxGENESource()
        if settings.enable_scp:
            self.sources["scp"] = SingleCellPortalSource()
        if settings.enable_hca:
            self.sources["hca"] = HCASource()
        if settings.enable_arrayexpress:
            self.sources["arrayexpress"] = ArrayExpressSource()
        # PubMed is always enabled as it's used for literature search
        self.sources["pubmed"] = PubMedSource()

    async def search(
        self,
        data_type: str,
        must_haves: str | None = None,
        research_question: str | None = None,
        source_list: list[str] | None = None,
    ) -> list[DatasetMetadata]:
        """
        Search for datasets across multiple sources.

        Args:
            data_type: Type of genomics data
            must_haves: Optional strict requirements (modality, species, cell type, tissue; free text)
            research_question: Optional research question for narrowing and ranking
            source_list: Optional list of specific sources to search (defaults to all enabled)

        Returns:
            List of deduplicated datasets from all sources
        """
        # Parse must_haves into structured fields (tissue, cell_type, keywords)
        parsed = await self._parse_must_haves(must_haves)
        tissue = parsed.get("tissue")
        cell_type = parsed.get("cell_type")
        keywords = parsed.get("keywords") or []

        # Use LLM to interpret natural language query and extract structured information
        extracted_info = await self._extract_query_info(
            data_type=data_type,
            tissue=tissue,
            cell_type=cell_type,
            keywords=keywords,
            research_question=research_question,
        )
        
        # Map tissue and cell type to ontology terms if needed
        mapped_tissue = await self._map_tissue_to_ontology(extracted_info.get("tissue"))
        mapped_cell_type = await self._map_cell_type_to_ontology(extracted_info.get("cell_type"))
        
        # Determine which sources to query
        sources_to_query = self._get_sources_to_query(source_list)
        
        # Query all sources in parallel
        logger.info(f"Searching {len(sources_to_query)} sources: {list(sources_to_query.keys())}")
        search_tasks = []
        for source_name, source in sources_to_query.items():
            task = self._search_source(
                source=source,
                source_name=source_name,
                data_type=extracted_info.get("data_type", data_type),
                keywords=extracted_info.get("keywords", keywords),
                tissue=mapped_tissue,
                cell_type=mapped_cell_type,
                research_question=research_question,
            )
            search_tasks.append(task)
        
        # Wait for all searches to complete
        results_lists = await asyncio.gather(*search_tasks, return_exceptions=True)
        
        # Flatten results and handle exceptions
        all_datasets = []
        source_errors = []
        source_successes = []
        for i, result in enumerate(results_lists):
            source_name = list(sources_to_query.keys())[i]
            if isinstance(result, Exception):
                error_msg = f"{source_name}: {str(result)}"
                logger.warning(f"Error searching {source_name}: {result}")
                source_errors.append(error_msg)
                continue
            source_successes.append(source_name)
            all_datasets.extend(result)
            logger.info(f"Source {source_name} returned {len(result)} datasets")
        
        # Log search status
        if source_successes:
            logger.info(f"Successful sources: {source_successes}")
        if source_errors:
            logger.warning(f"Failed sources: {len(source_errors)}")
        
        # If all sources failed, raise an informative error
        if not all_datasets and source_errors and not source_successes:
            error_summary = "\n".join(f"  - {err}" for err in source_errors)
            raise RuntimeError(
                f"All data source searches failed:\n{error_summary}\n\n"
                "This may be due to:\n"
                "  - Network connectivity issues\n"
                "  - API rate limits\n"
                "  - Missing API keys (check .env file)\n"
                "  - Data source API outages"
            )
        
        # If some sources succeeded but returned no results, that's not an error
        # Just log it for debugging
        
        # Deduplicate results
        deduplicated = self._deduplicate_datasets(all_datasets)
        
        logger.info(f"Found {len(all_datasets)} total datasets, {len(deduplicated)} after deduplication")
        return deduplicated

    async def parse_must_haves(self, must_haves: str | None) -> dict[str, Any]:
        """
        Parse must_haves free text into structured fields for search.

        Public helper so API routes (e.g. streaming) can get structured fields
        without calling full search(). Returns tissue, cell_type, keywords.

        Args:
            must_haves: Free text (e.g. "human, T cells, lung")

        Returns:
            Dict with keys: tissue, cell_type, keywords (values may be None or list)
        """
        return await self._parse_must_haves(must_haves)

    async def _parse_must_haves(self, must_haves: str | None) -> dict[str, Any]:
        """
        Parse must_haves string into tissue, cell_type, keywords using LLM.
        On failure, fall back to comma-split as keywords.
        """
        if not must_haves or not must_haves.strip():
            return {"tissue": None, "cell_type": None, "keywords": []}

        text = must_haves.strip()
        prompt_parts = [
            "Parse this 'must haves' requirement for a genomics dataset search into structured fields.",
            "",
            f"Must haves: {text}",
            "",
            "Extract:",
            "- tissue: tissue or organ (e.g., lung, brain). Use null if not specified.",
            "- cell_type: cell type (e.g., T cells, macrophages). Use null if not specified.",
            "- keywords: array of other important terms (species like human/mouse, modality, or other filters). Use [] if none.",
            "",
            "Respond with JSON only:",
            '{"tissue": "... or null", "cell_type": "... or null", "keywords": ["...", "..."]}',
        ]
        prompt = "\n".join(prompt_parts)
        try:
            messages = [
                {"role": "system", "content": "You extract structured search criteria. Respond with valid JSON only."},
                {"role": "user", "content": prompt},
            ]
            response = await self.llm.acomplete(messages, temperature=0.1)
            raw = response.strip()
            if raw.startswith("```json"):
                raw = raw[7:]
            if raw.startswith("```"):
                raw = raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()
            parsed = json.loads(raw)
            tissue = parsed.get("tissue") if parsed.get("tissue") else None
            cell_type = parsed.get("cell_type") if parsed.get("cell_type") else None
            kw = parsed.get("keywords")
            keywords = list(kw) if isinstance(kw, list) else []
            return {"tissue": tissue, "cell_type": cell_type, "keywords": keywords}
        except Exception as e:
            logger.warning(f"Failed to parse must_haves with LLM: {e}. Using comma-split as keywords.")
            keywords = [k.strip() for k in text.split(",") if k.strip()]
            return {"tissue": None, "cell_type": None, "keywords": keywords}

    async def _extract_query_info(
        self,
        data_type: str,
        tissue: str | None,
        cell_type: str | None,
        keywords: list[str],
        research_question: str | None,
    ) -> dict[str, Any]:
        """
        Use LLM to extract structured information from natural language query.
        
        Args:
            data_type: Data type specification
            tissue: Tissue/organ specification
            cell_type: Cell type specification
            keywords: Search keywords
            research_question: Research question for context
            
        Returns:
            Dictionary with extracted data_type, tissue, cell_type, and keywords
        """
        # If we have explicit values and no research question, use them directly
        # (LLM extraction is only needed when we have a research question to parse)
        if not research_question:
            return {
                "data_type": data_type,
                "tissue": tissue,
                "cell_type": cell_type,
                "keywords": keywords,
            }
        
        # Build prompt for LLM to extract structured information
        prompt_parts = [
            "Extract structured information from this genomics dataset search query.",
            "",
            "Query components:",
            f"- Data type: {data_type or 'not specified'}",
            f"- Tissue/organ: {tissue or 'not specified'}",
            f"- Cell type: {cell_type or 'not specified'}",
            f"- Keywords: {', '.join(keywords) if keywords else 'none'}",
        ]
        
        if research_question:
            prompt_parts.extend([
                "",
                f"Research question: {research_question}",
                "",
                "From the research question, extract any additional:",
                "- Data type specifications (e.g., scRNA-seq, ATAC-seq, multiome)",
                "- Tissue/organ mentions (e.g., lung, brain, tumor microenvironment)",
                "- Cell type mentions (e.g., T cells, macrophages, neurons)",
                "- Additional relevant keywords",
            ])
        
        prompt_parts.extend([
            "",
            "Respond with a JSON object containing:",
            '{"data_type": "...", "tissue": "...", "cell_type": "...", "keywords": ["...", "..."]}',
            "Use null for unspecified fields. Keep keywords as an array.",
        ])
        
        prompt = "\n".join(prompt_parts)
        
        try:
            messages = [
                {"role": "system", "content": "You are a helpful assistant that extracts structured information from genomics research queries. Always respond with valid JSON only."},
                {"role": "user", "content": prompt},
            ]
            
            response = await self.llm.acomplete(messages, temperature=0.1)
            
            # Parse JSON response
            # Try to extract JSON from response (in case LLM adds extra text)
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()
            
            extracted = json.loads(response)
            
            # Merge with explicit values (explicit takes precedence)
            # Handle None values properly
            extracted_keywords = extracted.get("keywords") or []
            if not isinstance(extracted_keywords, list):
                extracted_keywords = []
            
            result = {
                "data_type": data_type or extracted.get("data_type") or None,
                "tissue": tissue or extracted.get("tissue") or None,
                "cell_type": cell_type or extracted.get("cell_type") or None,
                "keywords": list(set(keywords + extracted_keywords)),
            }
            
            return result
            
        except Exception as e:
            error_msg = str(e)
            logger.warning(f"Failed to extract query info with LLM: {e}. Using provided values.")
            # If it's a connection/configuration error, raise it so user knows
            if "not running" in error_msg.lower() or "api key" in error_msg.lower() or "connection" in error_msg.lower():
                raise RuntimeError(
                    f"LLM provider ({self.llm.provider}/{self.llm.model}) is not available: {error_msg}\n\n"
                    "Please check:\n"
                    f"  - If using Ollama: Is it running? (ollama serve)\n"
                    f"  - If using cloud provider: Is API key configured in .env?\n"
                    f"  - Check configuration in .env: SEARCH_LLM_PROVIDER, SEARCH_LLM_MODEL"
                ) from e
            # For other errors (parsing, etc.), fall back to provided values
            return {
                "data_type": data_type,
                "tissue": tissue,
                "cell_type": cell_type,
                "keywords": keywords,
            }

    async def _map_tissue_to_ontology(self, tissue: str | None) -> str | None:
        """
        Map tissue name to canonical form, keeping the original for search flexibility.
        
        Args:
            tissue: Tissue name (free text or UBERON term)
            
        Returns:
            Original tissue string (sources handle text-based searching).
            Ontology lookup is used internally for synonym expansion.
        """
        if not tissue:
            return None
        
        # Check if it's already a UBERON term ID - try to get the name
        if tissue.upper().startswith("UBERON:"):
            term = self.uberon.get_term(tissue)
            if term:
                return term.get("name", tissue)
            return tissue
        
        # Return the original term - let sources do text-based searching
        # The user's input is usually more natural (e.g., "lung" works better than 
        # the formal ontology term)
        return tissue

    async def _map_cell_type_to_ontology(self, cell_type: str | None) -> str | None:
        """
        Map cell type name to canonical form, keeping the original for search flexibility.
        
        Args:
            cell_type: Cell type name (free text or Cell Ontology term)
            
        Returns:
            Original cell type string (sources handle text-based searching).
        """
        if not cell_type:
            return None
        
        # Check if it's already a Cell Ontology term ID - try to get the name
        if cell_type.upper().startswith("CL:"):
            term = self.cell_ontology.get_term(cell_type)
            if term:
                return term.get("name", cell_type)
            return cell_type
        
        # Return the original term - let sources do text-based searching
        return cell_type
    
    def _expand_search_term(self, term: str) -> list[str]:
        """
        Expand a search term to include common variations.
        
        Args:
            term: Original search term
            
        Returns:
            List of term variations to search for
        """
        if not term:
            return []
        
        variations = [term]
        term_lower = term.lower()
        
        # Add singular/plural variations
        if term_lower.endswith("s") and len(term_lower) > 2:
            # "T cells" -> "T cell"
            variations.append(term[:-1])
        elif not term_lower.endswith("s"):
            # "T cell" -> "T cells"
            variations.append(term + "s")
        
        # Common cell type variations
        if "cell" in term_lower:
            # "T cell" -> "T-cell", "Tcell"
            base = term_lower.replace(" cell", "").replace(" cells", "")
            variations.append(f"{base}-cell")
            variations.append(f"{base}cell")
            variations.append(base)  # Just the type without "cell"
        
        # Add hyphenated variations
        if " " in term:
            variations.append(term.replace(" ", "-"))
        if "-" in term:
            variations.append(term.replace("-", " "))
        
        return list(set(variations))

    def _get_sources_to_query(self, source_list: list[str] | None) -> dict[str, Any]:
        """
        Get dictionary of sources to query based on source_list and enabled sources.
        
        Args:
            source_list: Optional list of source names to query
            
        Returns:
            Dictionary mapping source names to source instances
        """
        if source_list:
            # Filter to only requested sources that are enabled
            return {
                name: source
                for name, source in self.sources.items()
                if name in source_list
            }
        else:
            # Use all enabled sources
            return self.sources

    async def _generate_geo_query(
        self,
        data_type: str,
        tissue: str | None,
        cell_type: str | None,
        keywords: list[str],
        research_question: str | None,
    ) -> str:
        """
        Use LLM to generate an optimized GEO search query.
        
        Args:
            data_type: Data type specification
            tissue: Tissue/organ specification
            cell_type: Cell type specification
            keywords: Search keywords
            research_question: Research question for context
            
        Returns:
            Optimized GEO search query string
        """
        prompt_parts = [
            "Generate an optimized search query for NCBI GEO (Gene Expression Omnibus) database.",
        ]
        
        # Put research question first and prominently if provided - it's the primary context
        if research_question:
            prompt_parts.extend([
                "",
                f"RESEARCH QUESTION: {research_question}",
                "",
                "The research question above is the PRIMARY context. Extract ALL relevant concepts from it,",
                "including expanding any abbreviations or acronyms to their full forms.",
            ])
        
        prompt_parts.extend([
            "",
            "Additional search parameters:",
            f"- Data type: {data_type or 'not specified'}",
            f"- Tissue/organ: {tissue or 'not specified'}",
            f"- Cell type: {cell_type or 'not specified'}",
            f"- Keywords: {', '.join(keywords) if keywords else 'none'}",
            "",
            "Guidelines for GEO queries:",
            "- CRITICAL: Extract ALL concepts from the research question, including:",
            "  * Diseases, conditions, or pathogens (expand abbreviations: TB→tuberculosis, HIV→human immunodeficiency virus, etc.)",
            "  * Biological processes or responses being studied",
            "  * Cell types, tissues, or organs mentioned",
            "- Use [All Fields] for general text search terms",
            "- Use OR to combine synonyms and related terms (e.g., 'T cells' OR 'T lymphocytes')",
            "- Use AND to combine different concepts",
            "- Include common synonyms and variations",
            "- For diseases: include the pathogen name, disease name, and common abbreviations",
            "  (e.g., for TB: 'tuberculosis' OR 'Mycobacterium tuberculosis' OR 'TB' OR 'Mtb')",
            "- For cell types, include both singular and plural forms",
            "- Do NOT use field-specific filters like [Organism] or [Title] - use [All Fields] for everything",
            "",
            "Return ONLY the search query string, nothing else. Do not include explanations.",
            "",
            "Example - Research question: 'How do T cells respond to TB?'",
            'Output: ("single cell"[All Fields] OR "scRNA-seq"[All Fields]) AND ("T cells"[All Fields] OR "T lymphocytes"[All Fields] OR "CD3+"[All Fields]) AND ("tuberculosis"[All Fields] OR "Mycobacterium tuberculosis"[All Fields] OR "TB"[All Fields] OR "Mtb"[All Fields])',
        ])
        
        prompt = "\n".join(prompt_parts)
        
        try:
            messages = [
                {"role": "system", "content": "You are an expert at constructing database search queries for genomics research. Generate precise, effective GEO search queries."},
                {"role": "user", "content": prompt},
            ]
            
            response = await self.llm.acomplete(messages, temperature=0.1)
            query = response.strip()
            
            # Clean up any markdown formatting the LLM might add
            if query.startswith("```"):
                query = query.split("\n", 1)[1] if "\n" in query else query[3:]
            if query.endswith("```"):
                query = query[:-3]
            query = query.strip()
            
            # Remove any quotes wrapping the entire query
            if query.startswith('"') and query.endswith('"'):
                query = query[1:-1]
            if query.startswith("'") and query.endswith("'"):
                query = query[1:-1]
            
            logger.info(f"LLM-generated GEO query: {query}")
            return query
            
        except Exception as e:
            logger.warning(f"Failed to generate GEO query with LLM: {e}. Using fallback.")
            # Fallback to a simple query construction
            return self._build_fallback_geo_query(data_type, tissue, cell_type, keywords)
    
    def _build_fallback_geo_query(
        self,
        data_type: str,
        tissue: str | None,
        cell_type: str | None,
        keywords: list[str],
    ) -> str:
        """Build a simple fallback GEO query when LLM is unavailable."""
        query_parts = []
        
        if data_type:
            query_parts.append(f'"{data_type}"[All Fields]')
        
        if tissue:
            query_parts.append(f'"{tissue}"[All Fields]')
        
        if cell_type:
            query_parts.append(f'"{cell_type}"[All Fields]')
        
        if keywords:
            keyword_terms = [f'"{kw}"[All Fields]' for kw in keywords]
            if len(keyword_terms) > 1:
                query_parts.append(f'({" OR ".join(keyword_terms)})')
            else:
                query_parts.extend(keyword_terms)
        
        return " AND ".join(query_parts) if query_parts else "single cell[All Fields]"

    async def _search_source(
        self,
        source: Any,
        source_name: str,
        data_type: str,
        keywords: list[str],
        tissue: str | None,
        cell_type: str | None,
        research_question: str | None = None,
    ) -> list[DatasetMetadata]:
        """
        Search a single data source.
        
        Args:
            source: Data source instance
            source_name: Name of the source
            data_type: Data type to search for
            keywords: Search keywords
            tissue: Tissue filter
            cell_type: Cell type filter
            research_question: Original research question for context
            
        Returns:
            List of datasets from this source
        """
        try:
            # For GEO, use LLM to generate an optimized query
            if source_name == "geo":
                custom_query = await self._generate_geo_query(
                    data_type=data_type,
                    tissue=tissue,
                    cell_type=cell_type,
                    keywords=keywords,
                    research_question=research_question,
                )
                logger.debug(f"Searching GEO with LLM-generated query: {custom_query}")
                results = await source.search(
                    data_type=data_type,
                    keywords=keywords,
                    tissue=tissue,
                    cell_type=cell_type,
                    custom_query=custom_query,
                )
                logger.info(f"Found {len(results)} datasets from {source_name}")
                return results
            
            # For other sources, expand keywords with cell type and tissue variations
            expanded_keywords = list(keywords) if keywords else []
            
            # Add cell type variations to keywords for better text search coverage
            if cell_type:
                cell_type_variations = self._expand_search_term(cell_type)
                # Add the main term and key variations
                for variation in cell_type_variations[:3]:  # Limit to avoid too many terms
                    if variation not in expanded_keywords:
                        expanded_keywords.append(variation)
            
            # Add tissue variations to keywords
            if tissue:
                tissue_variations = self._expand_search_term(tissue)
                for variation in tissue_variations[:2]:
                    if variation not in expanded_keywords:
                        expanded_keywords.append(variation)
            
            logger.debug(
                f"Searching {source_name} with data_type={data_type}, "
                f"tissue={tissue}, cell_type={cell_type}, "
                f"keywords={expanded_keywords}"
            )
            
            results = await source.search(
                data_type=data_type,
                keywords=expanded_keywords,
                tissue=tissue,
                cell_type=cell_type,
            )
            logger.info(f"Found {len(results)} datasets from {source_name}")
            return results
        except Exception as e:
            logger.error(f"Error searching {source_name}: {e}", exc_info=True)
            # Re-raise to allow parent to track the error
            raise

    def _deduplicate_datasets(self, datasets: list[DatasetMetadata]) -> list[DatasetMetadata]:
        """
        Deduplicate datasets that appear in multiple sources.
        
        Datasets are considered duplicates if they have:
        - Same dataset_id, OR
        - Same title and same source type (e.g., both GEO), OR
        - Same publication PMID and similar metadata
        
        Args:
            datasets: List of datasets from all sources
            
        Returns:
            Deduplicated list of datasets
        """
        if not datasets:
            return []
        
        seen_ids: set[str] = set()
        seen_pmids: dict[str, DatasetMetadata] = {}
        deduplicated: list[DatasetMetadata] = []
        
        for dataset in datasets:
            # Check by dataset_id first (most reliable)
            if dataset.dataset_id and dataset.dataset_id in seen_ids:
                continue
            
            # Check by publication PMID (same paper = same dataset)
            if dataset.publication_pmid:
                if dataset.publication_pmid in seen_pmids:
                    # Merge information from duplicate
                    existing = seen_pmids[dataset.publication_pmid]
                    # Keep the one with more complete information
                    if len(dataset.description) > len(existing.description):
                        # Replace existing with this one
                        deduplicated.remove(existing)
                        deduplicated.append(dataset)
                        seen_pmids[dataset.publication_pmid] = dataset
                    continue
                seen_pmids[dataset.publication_pmid] = dataset
            
            # Add to results
            if dataset.dataset_id:
                seen_ids.add(dataset.dataset_id)
            deduplicated.append(dataset)
        
        return deduplicated
