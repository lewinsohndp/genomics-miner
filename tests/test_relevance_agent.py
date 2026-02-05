"""Tests for relevance ranking agent."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from genomics_miner.agents.relevance_agent import RelevanceAgent
from genomics_miner.models.dataset import DatasetMetadata


class TestRelevanceAgent:
    """Test relevance ranking agent."""

    def test_agent_initialization(self):
        """Test that relevance agent can be initialized."""
        agent = RelevanceAgent()
        assert agent is not None
        assert agent.llm is not None
        assert agent.paperqa_docs is None  # Lazy initialization

    def test_get_paperqa_docs_creates_instance(self):
        """Test that PaperQA2 Docs instance is created on first access."""
        agent = RelevanceAgent()
        assert agent.paperqa_docs is None
        
        with patch("paperqa.Docs") as mock_docs_class:
            mock_docs_instance = MagicMock()
            mock_docs_class.return_value = mock_docs_instance
            
            docs = agent._get_paperqa_docs()
            
            assert docs == mock_docs_instance
            assert agent.paperqa_docs == mock_docs_instance
            mock_docs_class.assert_called_once()

    def test_get_paperqa_docs_reuses_instance(self):
        """Test that PaperQA2 Docs instance is reused on subsequent calls."""
        agent = RelevanceAgent()
        
        with patch("paperqa.Docs") as mock_docs_class:
            mock_docs_instance = MagicMock()
            mock_docs_class.return_value = mock_docs_instance
            
            docs1 = agent._get_paperqa_docs()
            docs2 = agent._get_paperqa_docs()
            
            assert docs1 == docs2 == mock_docs_instance
            mock_docs_class.assert_called_once()  # Only called once

    @pytest.mark.asyncio
    async def test_rank_empty_list(self):
        """Test ranking empty dataset list."""
        agent = RelevanceAgent()
        results = await agent.rank([], "What is the role of T cells in cancer?")
        assert results == []

    @pytest.mark.asyncio
    async def test_rank_empty_research_question(self):
        """Test ranking with empty research question."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )
        
        results = await agent.rank([dataset], "")
        
        assert len(results) == 1
        assert results[0].dataset == dataset
        assert results[0].relevance_score == 50.0
        assert "No research question provided" in results[0].ranking_rationale
        assert results[0].cited_papers == []

    @pytest.mark.asyncio
    async def test_rank_whitespace_only_research_question(self):
        """Test ranking with whitespace-only research question."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )
        
        results = await agent.rank([dataset], "   ")
        
        assert len(results) == 1
        assert results[0].relevance_score == 50.0
        assert "No research question provided" in results[0].ranking_rationale

    @pytest.mark.asyncio
    async def test_query_literature_context_success(self):
        """Test successful literature context query."""
        agent = RelevanceAgent()
        
        # Mock PaperQA2 result
        mock_result = MagicMock()
        mock_result.formatted_answer = "T cells play a crucial role in cancer immunity..."
        mock_result.context = "Recent studies show..."
        mock_result.sources = []
        
        with patch.object(agent, "_get_paperqa_docs") as mock_get_docs:
            mock_docs = MagicMock()
            mock_get_docs.return_value = mock_docs
            
            # Mock query_gen to return a generator
            def mock_query_gen(*args, **kwargs):
                yield mock_result
            
            mock_docs.query_gen = mock_query_gen
            
            context = await agent._query_literature_context("What is the role of T cells in cancer?")
            
            assert context["answer"] == "T cells play a crucial role in cancer immunity..."
            assert context["context"] == "Recent studies show..."
            assert isinstance(context["citations"], list)

    @pytest.mark.asyncio
    async def test_query_literature_context_no_results(self):
        """Test literature query with no results."""
        agent = RelevanceAgent()
        
        with patch.object(agent, "_get_paperqa_docs") as mock_get_docs:
            mock_docs = MagicMock()
            mock_get_docs.return_value = mock_docs
            
            # Mock query_gen to return empty generator
            def mock_query_gen(*args, **kwargs):
                return
                yield  # Empty generator
            
            mock_docs.query_gen = mock_query_gen
            
            context = await agent._query_literature_context("Test question")
            
            assert context["answer"] == ""
            assert context["context"] == ""
            assert context["citations"] == []

    @pytest.mark.asyncio
    async def test_query_literature_context_exception(self):
        """Test literature query handles exceptions gracefully."""
        agent = RelevanceAgent()
        
        with patch.object(agent, "_get_paperqa_docs") as mock_get_docs:
            mock_get_docs.side_effect = Exception("PaperQA2 error")
            
            context = await agent._query_literature_context("Test question")
            
            assert context["answer"] == ""
            assert context["context"] == ""
            assert context["citations"] == []

    def test_extract_citations_from_citations_attribute(self):
        """Test citation extraction from citations attribute."""
        agent = RelevanceAgent()
        
        # Create a simple object with citations attribute
        class MockResult:
            citations = ["12345678", "23456789"]
        
        mock_result = MockResult()
        
        citations = agent._extract_citations(mock_result)
        
        # Check that both citations are present (order may vary due to set deduplication)
        assert "12345678" in citations
        assert "23456789" in citations
        assert len(citations) == 2

    def test_extract_citations_from_sources(self):
        """Test citation extraction from sources."""
        agent = RelevanceAgent()
        
        # Create simple objects for sources
        class MockSource:
            def __init__(self, key):
                self.key = key
        
        class MockResult:
            def __init__(self):
                self.sources = [
                    MockSource("PMID: 12345678"),
                    MockSource("PMID: 23456789"),
                ]
        
        mock_result = MockResult()
        
        citations = agent._extract_citations(mock_result)
        
        assert "12345678" in citations
        assert "23456789" in citations

    def test_extract_citations_from_text(self):
        """Test citation extraction from formatted answer text."""
        agent = RelevanceAgent()
        
        # Create a simple object with formatted_answer and context
        class MockResult:
            formatted_answer = "This study (PMID: 12345678) shows that..."
            context = "Another study PMID: 23456789 found..."
        
        mock_result = MockResult()
        
        citations = agent._extract_citations(mock_result)
        
        assert "12345678" in citations
        assert "23456789" in citations

    def test_extract_citations_deduplicates(self):
        """Test that citation extraction deduplicates PMIDs."""
        agent = RelevanceAgent()
        
        mock_result = MagicMock()
        mock_result.formatted_answer = "PMID: 12345678 and PMID: 12345678 again"
        mock_result.citations = ["12345678"]
        
        citations = agent._extract_citations(mock_result)
        
        assert citations == ["12345678"]  # Should be deduplicated

    def test_extract_citations_handles_exception(self):
        """Test citation extraction handles exceptions gracefully."""
        agent = RelevanceAgent()
        
        mock_result = MagicMock()
        mock_result.citations = None
        mock_result.sources = None
        # Make accessing attributes raise exception
        mock_result.__getattribute__ = MagicMock(side_effect=Exception("Error"))
        
        citations = agent._extract_citations(mock_result)
        
        assert citations == []

    @pytest.mark.asyncio
    async def test_score_datasets_batch_success(self):
        """Test successful batch dataset relevance scoring."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="T cell cancer dataset",
            description="Single-cell RNA-seq of T cells in cancer",
            data_type="scRNA-seq",
            organism="Homo sapiens",
            tissue="tumor",
            cell_types=["T cell", "CD8+ T cell"],
            sample_count=10,
            cell_count=50000,
            abstract="This study examines T cells in cancer...",
        )
        
        literature_context = {
            "answer": "T cells are important in cancer immunity",
            "context": "Recent studies show...",
            "citations": ["12345678"],
        }
        
        # Batch format: DATASET N: SCORE=X | rationale
        mock_llm_response = """DATASET 1: SCORE=85 | This dataset is highly relevant because it focuses on T cells in cancer, which directly addresses the research question."""
        
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.return_value = mock_llm_response
            
            results = await agent._score_datasets_batch(
                [dataset], "What is the role of T cells in cancer?", literature_context
            )
            
            assert len(results) == 1
            score, rationale, citations = results[0]
            assert score == 85.0
            assert "relevant" in rationale.lower()
            assert citations == ["12345678"]
            mock_acomplete.assert_called_once()

    @pytest.mark.asyncio
    async def test_score_datasets_batch_score_clamping(self):
        """Test that batch scores are clamped to 0-100 range."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )
        
        literature_context = {"answer": "", "context": "", "citations": []}
        
        # Test score > 100
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.return_value = "DATASET 1: SCORE=150 | Test"
            
            results = await agent._score_datasets_batch(
                [dataset], "Test question", literature_context
            )
            
            assert len(results) == 1
            assert results[0][0] == 100.0
        
        # Test score < 0: regex matches positive numbers only, so unparseable -> default 50.0
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.return_value = "DATASET 1: SCORE=-10 | Test"
            
            results = await agent._score_datasets_batch(
                [dataset], "Test question", literature_context
            )
            
            assert len(results) == 1
            assert results[0][0] == 50.0

    @pytest.mark.asyncio
    async def test_score_datasets_batch_missing_score(self):
        """Test batch scoring when LLM response doesn't match expected format."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )
        
        literature_context = {"answer": "", "context": "", "citations": []}
        
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.return_value = "This dataset is relevant. RATIONALE: It matches the question."
            
            results = await agent._score_datasets_batch(
                [dataset], "Test question", literature_context
            )
            
            assert len(results) == 1
            score, rationale, _ = results[0]
            assert score == 50.0  # Default when unparseable
            assert "Unable to parse" in rationale

    @pytest.mark.asyncio
    async def test_score_datasets_batch_llm_exception(self):
        """Test batch scoring handles LLM exceptions gracefully."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )
        
        literature_context = {"answer": "", "context": "", "citations": []}
        
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.side_effect = Exception("LLM error")
            
            results = await agent._score_datasets_batch(
                [dataset], "Test question", literature_context
            )
            
            assert len(results) == 1
            score, rationale, citations = results[0]
            assert score == 50.0
            assert "Error" in rationale
            assert citations == []

    @pytest.mark.asyncio
    async def test_rank_single_dataset(self):
        """Test ranking a single dataset."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="T cell cancer dataset",
            description="Test",
            data_type="scRNA-seq",
        )
        
        # Mock literature query
        with patch.object(agent, "_query_literature_context") as mock_lit_query:
            mock_lit_query.return_value = {
                "answer": "T cells are important",
                "context": "Recent studies...",
                "citations": ["12345678"],
            }
            
            # Mock batch scoring (returns list of tuples, one per dataset)
            with patch.object(agent, "_score_datasets_batch") as mock_batch:
                mock_batch.return_value = [(85.0, "Highly relevant", ["12345678"])]
                
                results = await agent.rank([dataset], "What is the role of T cells in cancer?")
                
                assert len(results) == 1
                assert results[0].dataset == dataset
                assert results[0].relevance_score == 85.0
                assert results[0].ranking_rationale == "Highly relevant"
                assert results[0].cited_papers == ["12345678"]
                
                mock_lit_query.assert_called_once()
                mock_batch.assert_called_once()

    @pytest.mark.asyncio
    async def test_rank_multiple_datasets_sorts_by_score(self):
        """Test ranking multiple datasets sorts by score descending."""
        agent = RelevanceAgent()
        
        dataset1 = DatasetMetadata(
            dataset_id="GSE11111",
            source="geo",
            title="Dataset 1",
            description="Test",
            data_type="scRNA-seq",
        )
        
        dataset2 = DatasetMetadata(
            dataset_id="GSE22222",
            source="geo",
            title="Dataset 2",
            description="Test",
            data_type="scRNA-seq",
        )
        
        dataset3 = DatasetMetadata(
            dataset_id="GSE33333",
            source="geo",
            title="Dataset 3",
            description="Test",
            data_type="scRNA-seq",
        )
        
        # Mock literature query
        with patch.object(agent, "_query_literature_context") as mock_lit_query:
            mock_lit_query.return_value = {
                "answer": "",
                "context": "",
                "citations": [],
            }
            
            # Mock batch scoring - return (score, rationale, citations) for all 3 in one batch
            with patch.object(agent, "_score_datasets_batch") as mock_batch:
                mock_batch.return_value = [
                    (60.0, "Moderately relevant", []),
                    (90.0, "Highly relevant", []),
                    (75.0, "Very relevant", []),
                ]
                
                results = await agent.rank(
                    [dataset1, dataset2, dataset3], "Test question"
                )
                
                assert len(results) == 3
                # Should be sorted by score descending
                assert results[0].relevance_score == 90.0
                assert results[0].dataset == dataset2
                assert results[1].relevance_score == 75.0
                assert results[1].dataset == dataset3
                assert results[2].relevance_score == 60.0
                assert results[2].dataset == dataset1

    @pytest.mark.asyncio
    async def test_rank_handles_scoring_exceptions(self):
        """Test ranking handles exceptions during scoring gracefully."""
        agent = RelevanceAgent()
        
        dataset1 = DatasetMetadata(
            dataset_id="GSE11111",
            source="geo",
            title="Dataset 1",
            description="Test",
            data_type="scRNA-seq",
        )
        
        dataset2 = DatasetMetadata(
            dataset_id="GSE22222",
            source="geo",
            title="Dataset 2",
            description="Test",
            data_type="scRNA-seq",
        )
        
        # Mock literature query
        with patch.object(agent, "_query_literature_context") as mock_lit_query:
            mock_lit_query.return_value = {
                "answer": "",
                "context": "",
                "citations": [],
            }
            
            # Mock batch scoring raises -> whole batch gets 0.0 and error rationale
            with patch.object(agent, "_score_datasets_batch") as mock_batch:
                mock_batch.side_effect = Exception("Scoring error")
                
                results = await agent.rank([dataset1, dataset2], "Test question")
                
                assert len(results) == 2
                # Both get error score when batch fails
                assert results[0].relevance_score == 0.0
                assert results[1].relevance_score == 0.0
                assert "Error" in results[0].ranking_rationale
                assert "Error" in results[1].ranking_rationale

    @pytest.mark.asyncio
    async def test_rank_batch_processing(self):
        """Test that datasets are processed in batches (batch size 10)."""
        agent = RelevanceAgent()
        
        # Create 12 datasets -> 2 batches (10 + 2)
        datasets = [
            DatasetMetadata(
                dataset_id=f"GSE{i}",
                source="geo",
                title=f"Dataset {i}",
                description="Test",
                data_type="scRNA-seq",
            )
            for i in range(12)
        ]
        
        # Mock literature query
        with patch.object(agent, "_query_literature_context") as mock_lit_query:
            mock_lit_query.return_value = {
                "answer": "",
                "context": "",
                "citations": [],
            }
            
            # Mock batch scoring: first call 10 datasets, second call 2 datasets
            with patch.object(agent, "_score_datasets_batch") as mock_batch:
                def batch_return(datasets_batch, *_):
                    return [(50.0, "Test", []) for _ in datasets_batch]
                mock_batch.side_effect = batch_return
                
                results = await agent.rank(datasets, "Test question")
                
                assert len(results) == 12
                # Batch size is 10: 2 calls (10 + 2)
                assert mock_batch.call_count == 2

    @pytest.mark.asyncio
    async def test_rank_includes_literature_citations(self):
        """Test that literature citations are included in results."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )
        
        # Mock literature query with citations
        with patch.object(agent, "_query_literature_context") as mock_lit_query:
            mock_lit_query.return_value = {
                "answer": "T cells are important",
                "context": "Recent studies...",
                "citations": ["12345678", "23456789", "34567890"],
            }
            
            # Mock batch scoring
            with patch.object(agent, "_score_datasets_batch") as mock_batch:
                mock_batch.return_value = [(85.0, "Relevant", ["12345678", "23456789"])]
                
                results = await agent.rank([dataset], "Test question")
                
                assert len(results) == 1
                assert len(results[0].cited_papers) <= 10
                assert "12345678" in results[0].cited_papers

    @pytest.mark.asyncio
    async def test_rank_with_literature_context(self):
        """Test ranking uses literature context in scoring."""
        agent = RelevanceAgent()
        
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="T cell dataset",
            description="Test",
            data_type="scRNA-seq",
        )
        
        literature_context = {
            "answer": "T cells play a crucial role in cancer immunity",
            "context": "Recent studies show T cell infiltration...",
            "citations": ["12345678"],
        }
        
        # Mock literature query
        with patch.object(agent, "_query_literature_context") as mock_lit_query:
            mock_lit_query.return_value = literature_context
            
            # Mock batch scoring - verify it receives literature context
            with patch.object(agent, "_score_datasets_batch") as mock_batch:
                mock_batch.return_value = [(85.0, "Relevant", ["12345678"])]
                
                await agent.rank([dataset], "What is the role of T cells in cancer?")
                
                # Verify batch scoring was called with literature context (third positional arg)
                call_args = mock_batch.call_args
                assert call_args[0][2] == literature_context

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_query_literature_context_real_paperqa2(self):
        """Integration test: Actually query PaperQA2 for literature context."""
        agent = RelevanceAgent()
        
        # Query a real research question
        research_question = "What is the role of T cells in cancer immunity?"
        
        context = await agent._query_literature_context(research_question)
        
        # Should return some context (may be empty if PaperQA2 fails, but shouldn't raise)
        assert isinstance(context, dict)
        assert "answer" in context
        assert "context" in context
        assert "citations" in context
        assert isinstance(context["citations"], list)
        
        # If PaperQA2 worked, we should have some content
        # (but we allow empty in case of network/API issues)
        if context["answer"]:
            assert len(context["answer"]) > 0
            # Citations might be present
            if context["citations"]:
                # Citations should be strings (PMIDs)
                assert all(isinstance(c, str) for c in context["citations"])

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_rank_with_real_paperqa2(self):
        """Integration test: Rank datasets using real PaperQA2 queries."""
        agent = RelevanceAgent()
        
        # Create a test dataset
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="T cell cancer dataset",
            description="Single-cell RNA-seq of T cells in tumor microenvironment",
            data_type="scRNA-seq",
            organism="Homo sapiens",
            tissue="tumor",
            cell_types=["T cell", "CD8+ T cell"],
            sample_count=10,
            cell_count=50000,
            abstract="This study examines T cells in cancer...",
        )
        
        research_question = "What is the role of T cells in cancer immunity?"
        
        # Mock LLM to avoid requiring actual LLM calls (batch format: DATASET 1: SCORE=X | rationale)
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.return_value = """DATASET 1: SCORE=85 | This dataset is highly relevant because it focuses on T cells in cancer, which directly addresses the research question."""
            
            results = await agent.rank([dataset], research_question)
            
            assert len(results) == 1
            assert results[0].dataset == dataset
            assert results[0].relevance_score == 85.0
            # Should have attempted to query literature (may or may not have results)
            # The important thing is that it didn't crash and the ranking worked
