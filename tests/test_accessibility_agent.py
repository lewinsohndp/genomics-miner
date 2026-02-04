"""Tests for accessibility screener agent."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from genomics_miner.agents.accessibility_agent import AccessibilityAgent
from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata


class TestAccessibilityAgent:
    """Test accessibility screener agent."""

    def test_agent_initialization(self):
        """Test that accessibility agent can be initialized."""
        agent = AccessibilityAgent()
        assert agent is not None
        assert agent.llm is not None

    @pytest.mark.asyncio
    async def test_screen_empty_list(self):
        """Test screening empty dataset list."""
        agent = AccessibilityAgent()
        results = await agent.screen([])
        assert results == []

    @pytest.mark.asyncio
    async def test_screen_filters_inaccessible_datasets(self):
        """Test that inaccessible datasets are filtered out."""
        agent = AccessibilityAgent()

        # Create mock datasets
        accessible_dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset 1",
            description="Test",
            data_type="scRNA-seq",
        )

        inaccessible_dataset = DatasetMetadata(
            dataset_id="GSE67890",
            source="geo",
            title="Test Dataset 2",
            description="Test",
            data_type="scRNA-seq",
        )

        # Mock the source's check_accessibility method
        geo_source = agent._sources.get("geo")
        if geo_source is None:
            pytest.skip("GEO source not enabled")
        
        with patch.object(geo_source, "check_accessibility") as mock_check:
            mock_check.side_effect = [
                AccessibilityInfo(
                    is_available=True,
                    formats=["h5ad", "csv"],
                    requires_auth=False,
                    notes="Available",
                ),
                AccessibilityInfo(
                    is_available=False,
                    formats=[],
                    requires_auth=False,
                    notes="Not available",
                ),
            ]

            results = await agent.screen([accessible_dataset, inaccessible_dataset])

            # Should only return accessible dataset
            assert len(results) == 1
            assert results[0].dataset_id == "GSE12345"
            assert results[0].accessibility.is_available is True

    @pytest.mark.asyncio
    async def test_screen_updates_accessibility_info(self):
        """Test that screening updates dataset accessibility info."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )

        geo_source = agent._sources.get("geo")
        if geo_source is None:
            pytest.skip("GEO source not enabled")
        
        with patch.object(geo_source, "check_accessibility") as mock_check:
            mock_check.return_value = AccessibilityInfo(
                is_available=True,
                formats=["h5ad"],
                requires_auth=False,
                notes="Test notes",
            )

            results = await agent.screen([dataset])

            assert len(results) == 1
            assert results[0].accessibility is not None
            assert results[0].accessibility.is_available is True
            assert "h5ad" in results[0].accessibility.formats

    @pytest.mark.asyncio
    async def test_screen_handles_source_not_available(self):
        """Test handling when source is not available."""
        agent = AccessibilityAgent()

        # Create dataset with source that's disabled
        dataset = DatasetMetadata(
            dataset_id="test123",
            source="unknown_source",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )

        results = await agent.screen([dataset])

        # Should filter out dataset with unavailable source
        # The dataset should have accessibility set but marked as unavailable
        assert len(results) == 0
        assert dataset.accessibility is not None
        assert dataset.accessibility.is_available is False
        assert "Source not available" in dataset.accessibility.notes or "unknown source" in dataset.accessibility.notes.lower()

    @pytest.mark.asyncio
    async def test_screen_handles_exceptions(self):
        """Test that exceptions during checking are handled gracefully."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )

        geo_source = agent._sources.get("geo")
        if geo_source is None:
            pytest.skip("GEO source not enabled")
        
        with patch.object(geo_source, "check_accessibility") as mock_check:
            mock_check.side_effect = Exception("Network error")

            results = await agent.screen([dataset])

            # Should filter out dataset with error
            assert len(results) == 0
            assert dataset.accessibility is not None
            assert dataset.accessibility.is_available is False
            assert "Error" in dataset.accessibility.notes

    def test_detect_actual_source_geo(self):
        """Test detection of GEO source from dataset ID."""
        agent = AccessibilityAgent()

        assert agent._detect_actual_source("GSE12345") == "geo"
        assert agent._detect_actual_source("GDS12345") == "geo"
        assert agent._detect_actual_source("GSM12345") == "geo"
        assert agent._detect_actual_source("GPL12345") == "geo"

    def test_detect_actual_source_arrayexpress(self):
        """Test detection of ArrayExpress source from dataset ID."""
        agent = AccessibilityAgent()

        assert agent._detect_actual_source("E-MTAB-12345") == "arrayexpress"
        assert agent._detect_actual_source("E-GEOD-12345") == "arrayexpress"
        assert agent._detect_actual_source("E-MEXP-12345") == "arrayexpress"

    def test_detect_actual_source_unknown(self):
        """Test detection returns None for unknown sources."""
        agent = AccessibilityAgent()

        assert agent._detect_actual_source("SRP12345") is None  # SRA not implemented
        assert agent._detect_actual_source("unknown123") is None

    @pytest.mark.asyncio
    async def test_screen_pubmed_dataset_routes_to_actual_source(self):
        """Test that PubMed-sourced datasets route to actual source."""
        agent = AccessibilityAgent()

        # Create PubMed-sourced dataset with GEO accession
        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="pubmed",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )

        # Mock GEO source check_accessibility
        geo_source = agent._sources.get("geo")
        if geo_source is None:
            pytest.skip("GEO source not enabled")
        
        with patch.object(geo_source, "check_accessibility") as mock_geo_check:
            mock_geo_check.return_value = AccessibilityInfo(
                is_available=True,
                formats=["h5ad"],
                requires_auth=False,
                notes="Available via GEO",
            )

            results = await agent.screen([dataset])

            # Should route to GEO and check accessibility
            assert len(results) == 1
            mock_geo_check.assert_called_once_with("GSE12345")

    def test_needs_llm_interpretation_ambiguous_notes(self):
        """Test that ambiguous notes trigger LLM interpretation."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )

        # Ambiguous accessibility info
        ambiguous_info = AccessibilityInfo(
            is_available=True,
            formats=[],
            requires_auth=False,
            notes="Data may require special access request",
        )

        assert agent._needs_llm_interpretation(ambiguous_info, dataset) is True

    def test_needs_llm_interpretation_missing_formats(self):
        """Test that missing formats trigger LLM interpretation."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )

        # Missing formats but available
        info = AccessibilityInfo(
            is_available=True,
            formats=[],
            requires_auth=False,
            notes="Dataset is available",
        )

        assert agent._needs_llm_interpretation(info, dataset) is True

    def test_needs_llm_interpretation_clear_info(self):
        """Test that clear accessibility info doesn't need LLM interpretation."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )

        # Clear accessibility info
        clear_info = AccessibilityInfo(
            is_available=True,
            formats=["h5ad", "csv"],
            requires_auth=False,
            notes="Publicly available",
        )

        assert agent._needs_llm_interpretation(clear_info, dataset) is False

    def test_needs_llm_interpretation_not_available(self):
        """Test that unavailable datasets don't need LLM interpretation."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
        )

        # Not available
        info = AccessibilityInfo(
            is_available=False,
            formats=[],
            requires_auth=False,
            notes="Not available",
        )

        assert agent._needs_llm_interpretation(info, dataset) is False

    @pytest.mark.asyncio
    async def test_interpret_with_llm_success(self):
        """Test LLM interpretation with successful JSON parsing."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
            url="https://example.com",
        )

        original_info = AccessibilityInfo(
            is_available=True,
            formats=[],
            requires_auth=False,
            notes="May require access",
        )

        # Mock LLM response with valid JSON
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.return_value = '{"is_available": true, "formats": ["h5ad", "csv"], "requires_auth": false, "notes": "Interpreted as available"}'

            result = await agent._interpret_with_llm(original_info, dataset)

            assert result.is_available is True
            assert "h5ad" in result.formats
            assert "csv" in result.formats
            assert "Interpreted" in result.notes

    @pytest.mark.asyncio
    async def test_interpret_with_llm_json_parsing_failure(self):
        """Test LLM interpretation when JSON parsing fails."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
            url="https://example.com",
        )

        original_info = AccessibilityInfo(
            is_available=True,
            formats=[],
            requires_auth=False,
            notes="May require access",
        )

        # Mock LLM response with invalid JSON
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.return_value = "This is not JSON"

            result = await agent._interpret_with_llm(original_info, dataset)

            # Should return original info with LLM interpretation appended
            assert result.is_available == original_info.is_available
            assert "LLM interpretation" in result.notes

    @pytest.mark.asyncio
    async def test_interpret_with_llm_exception(self):
        """Test LLM interpretation when LLM call fails."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
            url="https://example.com",
        )

        original_info = AccessibilityInfo(
            is_available=True,
            formats=[],
            requires_auth=False,
            notes="May require access",
        )

        # Mock LLM to raise exception
        with patch.object(agent.llm, "acomplete") as mock_acomplete:
            mock_acomplete.side_effect = Exception("LLM error")

            result = await agent._interpret_with_llm(original_info, dataset)

            # Should return original info with error note
            assert result.is_available == original_info.is_available
            assert "LLM interpretation failed" in result.notes

    @pytest.mark.asyncio
    async def test_screen_with_llm_interpretation(self):
        """Test screening with LLM interpretation triggered."""
        agent = AccessibilityAgent()

        dataset = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            description="Test",
            data_type="scRNA-seq",
            url="https://example.com",
        )

        geo_source = agent._sources.get("geo")
        if geo_source is None:
            pytest.skip("GEO source not enabled")
        
        # Mock source to return ambiguous info
        with patch.object(geo_source, "check_accessibility") as mock_check:
            mock_check.return_value = AccessibilityInfo(
                is_available=True,
                formats=[],
                requires_auth=False,
                notes="Data may require special access",
            )

            # Mock LLM interpretation
            with patch.object(agent, "_interpret_with_llm") as mock_llm:
                mock_llm.return_value = AccessibilityInfo(
                    is_available=True,
                    formats=["h5ad"],
                    requires_auth=False,
                    notes="LLM interpreted as available",
                )

                results = await agent.screen([dataset])

                # Should call LLM interpretation
                mock_llm.assert_called_once()
                assert len(results) == 1
                assert results[0].accessibility.formats == ["h5ad"]

    @pytest.mark.asyncio
    async def test_screen_parallel_execution(self):
        """Test that multiple datasets are checked in parallel."""
        agent = AccessibilityAgent()

        datasets = [
            DatasetMetadata(
                dataset_id=f"GSE{i}",
                source="geo",
                title=f"Test Dataset {i}",
                description="Test",
                data_type="scRNA-seq",
            )
            for i in range(5)
        ]

        geo_source = agent._sources.get("geo")
        if geo_source is None:
            pytest.skip("GEO source not enabled")
        
        # Mock all source checks
        with patch.object(geo_source, "check_accessibility") as mock_check:
            mock_check.return_value = AccessibilityInfo(
                is_available=True,
                formats=["h5ad"],
                requires_auth=False,
                notes="Available",
            )

            results = await agent.screen(datasets)

            # Should check all datasets
            assert mock_check.call_count == 5
            assert len(results) == 5
