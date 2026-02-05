"""Relevance ranking agent using literature-informed scoring."""

import asyncio
import logging
import re
from typing import Any

import paperqa

from genomics_miner.agents.llm_provider import LLMProvider
from genomics_miner.config import settings
from genomics_miner.models.dataset import DatasetMetadata
from genomics_miner.models.result import RankedResult

logger = logging.getLogger(__name__)


class RelevanceAgent:
    """Ranks datasets by relevance to research question using literature context."""

    def __init__(self):
        """Initialize relevance agent with configured LLM and PaperQA2."""
        self.llm = LLMProvider(
            provider=settings.rank_llm_provider,
            model=settings.rank_llm_model,
        )
        # Initialize PaperQA2 Docs for literature queries
        # PaperQA2 can search PubMed directly, so we don't need to pre-populate
        self.paperqa_docs = None

    def _get_paperqa_docs(self) -> paperqa.Docs:
        """Get or create PaperQA2 Docs instance."""
        if self.paperqa_docs is None:
            self.paperqa_docs = paperqa.Docs()
        return self.paperqa_docs

    async def _query_literature_context(
        self, research_question: str
    ) -> dict[str, Any]:
        """
        Query literature using PaperQA2 to understand biological context.

        Args:
            research_question: Research question to query literature about

        Returns:
            Dictionary with literature context, answer, and citations
        """
        try:
            docs = self._get_paperqa_docs()
            
            # Build a query that searches for relevant literature
            query = (
                f"What is known about: {research_question}? "
                f"Focus on experimental approaches, datasets used, and biological context."
            )
            
            # Query PaperQA2 - it can search PubMed directly or use pre-added papers
            # Run in executor since PaperQA2 may not be fully async
            loop = asyncio.get_event_loop()
            
            def query_papers():
                """Query papers synchronously."""
                try:
                    # PaperQA2's query_gen can search PubMed if no papers are added
                    # or query from pre-added papers
                    results = list(
                        docs.query_gen(
                            query,
                            length_prompt="use 200-300 words",
                            marginal_relevance=True,
                            k=5,  # Retrieve top 5 papers
                            max_sources=5,
                        )
                    )
                    if results:
                        # Get the most recent/complete result
                        result = results[-1]
                        answer = ""
                        context = ""
                        
                        # Extract answer and context from result
                        if hasattr(result, "formatted_answer"):
                            answer = str(result.formatted_answer)
                        elif hasattr(result, "answer"):
                            answer = str(result.answer)
                        elif hasattr(result, "text"):
                            answer = str(result.text)
                        
                        if hasattr(result, "context"):
                            context = str(result.context)
                        elif hasattr(result, "sources"):
                            # Build context from sources
                            context = "\n".join([
                                str(s) for s in result.sources[:3]
                            ])
                        
                        return {
                            "answer": answer,
                            "context": context,
                            "citations": self._extract_citations(result),
                        }
                    return {"answer": "", "context": "", "citations": []}
                except Exception as e:
                    logger.warning(f"PaperQA2 query failed: {e}")
                    # If PaperQA2 fails, return empty context (will fall back to metadata-only scoring)
                    return {"answer": "", "context": "", "citations": []}
            
            return await loop.run_in_executor(None, query_papers)
            
        except Exception as e:
            logger.warning(f"Literature query failed: {e}")
            return {"answer": "", "context": "", "citations": []}

    def _extract_citations(self, result: Any) -> list[str]:
        """
        Extract PMID citations from PaperQA2 result.

        Args:
            result: PaperQA2 query result

        Returns:
            List of PMID strings
        """
        citations = []
        try:
            # Try to extract citations from result
            # PaperQA2 results may have citations in various formats
            if hasattr(result, "citations"):
                citations = result.citations
            elif hasattr(result, "sources"):
                # Extract PMIDs from sources
                for source in result.sources:
                    if hasattr(source, "key"):
                        # Look for PMID pattern in key or citation
                        pmid_match = re.search(r"PMID[:\s]*(\d+)", str(source.key), re.IGNORECASE)
                        if pmid_match:
                            citations.append(pmid_match.group(1))
                    elif hasattr(source, "citation"):
                        pmid_match = re.search(r"PMID[:\s]*(\d+)", str(source.citation), re.IGNORECASE)
                        if pmid_match:
                            citations.append(pmid_match.group(1))
            
            # Also try to extract from formatted answer/context
            text_to_search = ""
            if hasattr(result, "formatted_answer"):
                text_to_search += str(result.formatted_answer)
            if hasattr(result, "context"):
                text_to_search += str(result.context)
            
            # Extract PMIDs from text
            pmid_pattern = r"PMID[:\s]*(\d+)"
            found_pmids = re.findall(pmid_pattern, text_to_search, re.IGNORECASE)
            citations.extend(found_pmids)
            
            # Deduplicate and return
            return list(set(citations))
            
        except Exception as e:
            logger.debug(f"Citation extraction failed: {e}")
            return []

    async def _score_datasets_batch(
        self,
        datasets: list[DatasetMetadata],
        research_question: str,
        literature_context: dict[str, Any],
    ) -> list[tuple[float, str, list[str]]]:
        """
        Score multiple datasets in a single LLM call to reduce API requests.

        Args:
            datasets: List of datasets to score (max ~10 for context limits)
            research_question: Research question
            literature_context: Literature context from PaperQA2

        Returns:
            List of tuples (score, rationale, cited_pmids) for each dataset
        """
        if not datasets:
            return []
        
        # Build dataset summaries
        dataset_summaries = []
        for i, dataset in enumerate(datasets):
            summary = f"""
[DATASET {i+1}]
ID: {dataset.dataset_id}
Title: {dataset.title}
Source: {dataset.source}
Data Type: {dataset.data_type}
Organism: {dataset.organism}
Tissue: {dataset.tissue}
Cell Types: {', '.join(dataset.cell_types) if dataset.cell_types else 'Not specified'}
Cells: {dataset.cell_count if dataset.cell_count else 'Unknown'}
Description: {dataset.description[:300] if dataset.description else 'No description'}
"""
            dataset_summaries.append(summary)
        
        all_datasets_text = "\n".join(dataset_summaries)
        
        # Build literature context summary
        lit_context_str = ""
        if literature_context.get("answer"):
            lit_context_str = f"\n\nRelevant Literature Context:\n{literature_context['answer'][:500]}"
        
        # Build LLM prompt for batch scoring
        prompt = f"""You are evaluating genomics datasets for their relevance to a research question.
Score each dataset on a scale of 0-100 based on:
- Metadata match (data type, tissue, cell types, organism)
- Biological plausibility for the research question
- Experimental design quality (sample/cell counts)

Research Question: {research_question}
{lit_context_str}

Datasets to evaluate:
{all_datasets_text}

For EACH dataset, provide a score and brief rationale (1-2 sentences).
Format your response as a list, one per dataset:

DATASET 1: SCORE=<number> | <rationale>
DATASET 2: SCORE=<number> | <rationale>
...and so on for all {len(datasets)} datasets.
"""

        cited_pmids = literature_context.get("citations", [])
        
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert bioinformatician. Be concise but accurate in your evaluations.",
                },
                {"role": "user", "content": prompt},
            ]
            
            response = await self.llm.acomplete(messages, temperature=0.3)
            
            # Parse batch response
            results = []
            for i, dataset in enumerate(datasets):
                # Look for pattern: DATASET N: SCORE=X | rationale
                pattern = rf"DATASET\s*{i+1}\s*:\s*SCORE\s*=\s*(\d+(?:\.\d+)?)\s*\|\s*(.+?)(?=DATASET\s*\d+|$)"
                match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
                
                if match:
                    score = float(match.group(1))
                    score = max(0.0, min(100.0, score))
                    rationale = match.group(2).strip()
                    if cited_pmids:
                        rationale += f" [Cited: {', '.join(cited_pmids[:3])}]"
                    results.append((score, rationale, cited_pmids[:5]))
                else:
                    # Fallback: try simpler pattern or default
                    results.append((50.0, "Unable to parse evaluation.", []))
            
            return results
            
        except Exception as e:
            logger.error(f"Batch LLM scoring failed: {e}")
            # Return default scores for all datasets
            return [(50.0, f"Error during evaluation: {str(e)}", []) for _ in datasets]

    async def rank(
        self, datasets: list[DatasetMetadata], research_question: str
    ) -> list[RankedResult]:
        """
        Rank datasets by relevance to research question using literature context.

        Args:
            datasets: List of datasets to rank
            research_question: Research question to evaluate against

        Returns:
            List of ranked results with scores and rationale, sorted by relevance score (descending)
        """
        if not datasets:
            return []
        
        if not research_question or not research_question.strip():
            # If no research question, return datasets with neutral scores
            logger.warning("No research question provided, using neutral scoring")
            return [
                RankedResult(
                    dataset=d,
                    relevance_score=50.0,
                    ranking_rationale="No research question provided for evaluation.",
                    cited_papers=[],
                )
                for d in datasets
            ]
        
        logger.info(f"Ranking {len(datasets)} datasets for question: {research_question}")
        
        # Step 1: Query literature for biological context (1 LLM call)
        logger.info("Querying literature for biological context...")
        literature_context = await self._query_literature_context(research_question)
        
        if literature_context.get("answer"):
            logger.info(f"Retrieved literature context with {len(literature_context.get('citations', []))} citations")
        else:
            logger.warning("No literature context retrieved, proceeding with dataset metadata only")
        
        # Step 2: Score datasets in batches (1 LLM call per batch of 10)
        # This dramatically reduces API calls: 50 datasets = 5 calls instead of 50
        logger.info("Scoring datasets in batches...")
        ranked_results = []
        
        batch_size = 10  # Score 10 datasets per LLM call
        batches = [datasets[i:i + batch_size] for i in range(0, len(datasets), batch_size)]
        
        logger.info(f"Processing {len(batches)} batches of up to {batch_size} datasets each")
        
        for batch_idx, batch in enumerate(batches):
            logger.debug(f"Scoring batch {batch_idx + 1}/{len(batches)} ({len(batch)} datasets)")
            
            try:
                batch_results = await self._score_datasets_batch(
                    batch, research_question, literature_context
                )
                
                for dataset, (score, rationale, cited_pmids) in zip(batch, batch_results):
                    ranked_results.append(
                        RankedResult(
                            dataset=dataset,
                            relevance_score=score,
                            ranking_rationale=rationale,
                            cited_papers=cited_pmids,
                        )
                    )
            except Exception as e:
                logger.error(f"Batch {batch_idx + 1} scoring failed: {e}")
                # Add default scores for failed batch
                for dataset in batch:
                    ranked_results.append(
                        RankedResult(
                            dataset=dataset,
                            relevance_score=0.0,
                            ranking_rationale=f"Error during evaluation: {str(e)}",
                            cited_papers=[],
                        )
                    )
        
        # Step 3: Sort by relevance score (descending)
        ranked_results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        logger.info(f"Ranked {len(ranked_results)} datasets, top score: {ranked_results[0].relevance_score if ranked_results else 'N/A'}")
        
        return ranked_results
