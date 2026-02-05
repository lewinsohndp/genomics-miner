"""Tests for data source connectors (MVP: GEO only)."""

import pytest

from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources import DataSource, GEOSource


class TestDataSourceInstantiation:
    """Test that GEO data source can be instantiated."""

    def test_geo_source_instantiation(self):
        """Test GEO source can be instantiated."""
        source = GEOSource()
        assert source is not None


@pytest.mark.asyncio
class TestGEOSource:
    """Test GEO data source connector."""

    async def test_search_returns_list(self):
        """Test that search returns a list."""
        source = GEOSource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["lung", "single cell"],
            tissue="lung",
        )
        assert isinstance(results, list)
        # Results may be empty if no matches, but should be a list
        for result in results:
            assert isinstance(result, DatasetMetadata)

    async def test_search_with_empty_keywords(self):
        """Test search with empty keywords."""
        source = GEOSource()
        results = await source.search(data_type="scRNA-seq", keywords=[])
        assert isinstance(results, list)

    async def test_check_accessibility_returns_info(self):
        """Test that check_accessibility returns AccessibilityInfo."""
        source = GEOSource()
        # Test with a known GEO dataset ID (GSE1563 is a small test dataset)
        info = await source.check_accessibility("GSE1563")
        assert isinstance(info, AccessibilityInfo)
        assert isinstance(info.is_available, bool)
        assert isinstance(info.formats, list)
        assert isinstance(info.requires_auth, bool)


class TestDataSourceInterface:
    """Test that GEO source implements the DataSource interface correctly."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source_class", [GEOSource])
    async def test_all_sources_have_search_method(self, source_class):
        """Test that source implements search method."""
        source = source_class()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["test"],
        )
        assert isinstance(results, list)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source_class", [GEOSource])
    async def test_all_sources_have_check_accessibility_method(self, source_class):
        """Test that source implements check_accessibility method."""
        source = source_class()
        info = await source.check_accessibility("test_id")
        assert isinstance(info, AccessibilityInfo)

    def test_geo_is_data_source_subclass(self):
        """Test GEOSource is a subclass of DataSource."""
        assert issubclass(GEOSource, DataSource)


@pytest.mark.integration
@pytest.mark.asyncio
class TestIntegration:
    """Integration tests that make real API calls."""

    async def test_geo_search_real(self):
        """Test GEO search with real API call."""
        source = GEOSource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["lung"],
        )
        # Should return some results for a common search term
        assert isinstance(results, list)
        # If we get results, verify structure
        if results:
            result = results[0]
            assert result.dataset_id
            assert result.source == "geo"
            assert result.title
