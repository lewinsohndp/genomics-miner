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

    async def _score_dataset_relevance(
        self,
        dataset: DatasetMetadata,
        research_question: str,
        literature_context: dict[str, Any],
    ) -> tuple[float, str, list[str]]:
        """
        Score a dataset's relevance using LLM with literature context.

        Args:
            dataset: Dataset to score
            research_question: Research question
            literature_context: Literature context from PaperQA2

        Returns:
            Tuple of (score, rationale, cited_pmids)
        """
        # Build dataset summary
        dataset_summary = f"""
Dataset: {dataset.title}
Source: {dataset.source} ({dataset.dataset_id})
Data Type: {dataset.data_type}
Organism: {dataset.organism}
Tissue: {dataset.tissue}
Cell Types: {', '.join(dataset.cell_types) if dataset.cell_types else 'Not specified'}
Samples: {dataset.sample_count if dataset.sample_count else 'Unknown'}
Cells: {dataset.cell_count if dataset.cell_count else 'Unknown'}
Description: {dataset.description[:500] if dataset.description else 'No description'}
Abstract: {dataset.abstract[:500] if dataset.abstract else 'No abstract'}
"""
        
        # Build literature context summary
        lit_context_str = ""
        if literature_context.get("answer"):
            lit_context_str = f"\n\nRelevant Literature Context:\n{literature_context['answer']}"
        if literature_context.get("context"):
            lit_context_str += f"\n\nAdditional Context:\n{literature_context['context'][:500]}"
        
        # Build LLM prompt
        prompt = f"""You are evaluating genomics datasets for their relevance to a research question. 
Consider the dataset metadata, biological plausibility, experimental design quality, and prior literature.

Research Question: {research_question}

Dataset Information:
{dataset_summary}
{lit_context_str}

Evaluate this dataset's relevance to the research question on a scale of 0-100, considering:

1. **Metadata Match** (0-25 points): How well does the dataset's data type, tissue, cell types, and organism match what's needed for the question?

2. **Biological Plausibility** (0-25 points): Does this tissue/cell type combination make biological sense for addressing the research question? Consider the literature context provided.

3. **Prior Literature** (0-25 points): Based on the literature context, have similar datasets been used to study this question? Does this dataset fit established experimental approaches?

4. **Experimental Design Quality** (0-25 points): Consider sample size, cell count, experimental conditions, and data quality indicators.

Provide:
1. A relevance score from 0-100 (as a number only, e.g., "85")
2. A detailed rationale (2-4 sentences) explaining the score, citing specific aspects of the dataset and literature where relevant

Format your response as:
SCORE: <number>
RATIONALE: <explanation>
"""

        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert bioinformatician evaluating genomics datasets for research relevance.",
                },
                {"role": "user", "content": prompt},
            ]
            
            response = await self.llm.acomplete(messages, temperature=0.3)
            
            # Parse response
            score = 50.0  # Default score
            rationale = "Unable to generate detailed evaluation."
            cited_pmids = literature_context.get("citations", [])
            
            # Extract score
            score_match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", response, re.IGNORECASE)
            if score_match:
                score = float(score_match.group(1))
                score = max(0.0, min(100.0, score))  # Clamp to 0-100
            
            # Extract rationale
            rationale_match = re.search(
                r"RATIONALE:\s*(.+?)(?:\n\n|\Z)", response, re.IGNORECASE | re.DOTALL
            )
            if rationale_match:
                rationale = rationale_match.group(1).strip()
            else:
                # Fallback: use the response as rationale
                rationale = response.strip()
            
            # Add literature citations to rationale if available
            if cited_pmids:
                citation_str = f" [Cited papers: {', '.join(cited_pmids[:5])}]"
                rationale += citation_str
            
            return score, rationale, cited_pmids[:10]  # Limit to 10 citations
            
        except Exception as e:
            logger.error(f"LLM scoring failed for dataset {dataset.dataset_id}: {e}")
            return 50.0, f"Error during evaluation: {str(e)}", []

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
        
        # Step 1: Query literature for biological context
        logger.info("Querying literature for biological context...")
        literature_context = await self._query_literature_context(research_question)
        
        if literature_context.get("answer"):
            logger.info(f"Retrieved literature context with {len(literature_context.get('citations', []))} citations")
        else:
            logger.warning("No literature context retrieved, proceeding with dataset metadata only")
        
        # Step 2: Score each dataset
        logger.info("Scoring datasets...")
        ranked_results = []
        
        # Process datasets in parallel batches to speed up scoring
        batch_size = 5
        for i in range(0, len(datasets), batch_size):
            batch = datasets[i : i + batch_size]
            tasks = [
                self._score_dataset_relevance(d, research_question, literature_context)
                for d in batch
            ]
            scores = await asyncio.gather(*tasks, return_exceptions=True)
            
            for dataset, score_result in zip(batch, scores):
                if isinstance(score_result, Exception):
                    logger.error(f"Scoring failed for {dataset.dataset_id}: {score_result}")
                    ranked_results.append(
                        RankedResult(
                            dataset=dataset,
                            relevance_score=0.0,
                            ranking_rationale=f"Error during evaluation: {str(score_result)}",
                            cited_papers=[],
                        )
                    )
                else:
                    score, rationale, cited_pmids = score_result
                    ranked_results.append(
                        RankedResult(
                            dataset=dataset,
                            relevance_score=score,
                            ranking_rationale=rationale,
                            cited_papers=cited_pmids,
                        )
                    )
        
        # Step 3: Sort by relevance score (descending)
        ranked_results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        logger.info(f"Ranked {len(ranked_results)} datasets, top score: {ranked_results[0].relevance_score if ranked_results else 'N/A'}")
        
        return ranked_results
