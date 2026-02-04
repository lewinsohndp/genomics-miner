"""Tests for data source connectors."""

import pytest
from genomics_miner.models.dataset import AccessibilityInfo, DatasetMetadata
from genomics_miner.sources import (
    ArrayExpressSource,
    CELLxGENESource,
    GEOSource,
    HCASource,
    PubMedSource,
    SingleCellPortalSource,
)


class TestDataSourceInstantiation:
    """Test that all data sources can be instantiated."""

    def test_geo_source_instantiation(self):
        """Test GEO source can be instantiated."""
        source = GEOSource()
        assert source is not None

    def test_cellxgene_source_instantiation(self):
        """Test CELLxGENE source can be instantiated."""
        source = CELLxGENESource()
        assert source is not None

    def test_hca_source_instantiation(self):
        """Test HCA source can be instantiated."""
        source = HCASource()
        assert source is not None

    def test_scp_source_instantiation(self):
        """Test Single Cell Portal source can be instantiated."""
        source = SingleCellPortalSource()
        assert source is not None

    def test_arrayexpress_source_instantiation(self):
        """Test ArrayExpress source can be instantiated."""
        source = ArrayExpressSource()
        assert source is not None

    def test_pubmed_source_instantiation(self):
        """Test PubMed source can be instantiated."""
        source = PubMedSource()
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


@pytest.mark.asyncio
class TestCELLxGENESource:
    """Test CELLxGENE Census data source connector."""

    async def test_search_returns_list(self):
        """Test that search returns a list."""
        source = CELLxGENESource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["lung"],
            tissue="lung",
        )
        assert isinstance(results, list)
        for result in results:
            assert isinstance(result, DatasetMetadata)

    async def test_check_accessibility_returns_info(self):
        """Test that check_accessibility returns AccessibilityInfo."""
        source = CELLxGENESource()
        # CELLxGENE datasets are always accessible
        info = await source.check_accessibility("test_dataset_id")
        assert isinstance(info, AccessibilityInfo)
        assert info.is_available is True
        assert "h5ad" in info.formats or "soma" in info.formats


@pytest.mark.asyncio
class TestHCASource:
    """Test HCA data source connector."""

    async def test_search_returns_list(self):
        """Test that search returns a list."""
        source = HCASource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["lung"],
            tissue="lung",
        )
        assert isinstance(results, list)
        for result in results:
            assert isinstance(result, DatasetMetadata)

    async def test_check_accessibility_returns_info(self):
        """Test that check_accessibility returns AccessibilityInfo."""
        source = HCASource()
        info = await source.check_accessibility("test_project_id")
        assert isinstance(info, AccessibilityInfo)


@pytest.mark.asyncio
class TestSingleCellPortalSource:
    """Test Single Cell Portal data source connector."""

    async def test_search_returns_list(self):
        """Test that search returns a list."""
        source = SingleCellPortalSource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["lung"],
            tissue="lung",
        )
        assert isinstance(results, list)
        for result in results:
            assert isinstance(result, DatasetMetadata)

    async def test_check_accessibility_returns_info(self):
        """Test that check_accessibility returns AccessibilityInfo."""
        source = SingleCellPortalSource()
        info = await source.check_accessibility("test_study_id")
        assert isinstance(info, AccessibilityInfo)


@pytest.mark.asyncio
class TestArrayExpressSource:
    """Test ArrayExpress data source connector."""

    async def test_search_returns_list(self):
        """Test that search returns a list."""
        source = ArrayExpressSource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["lung"],
            tissue="lung",
        )
        assert isinstance(results, list)
        for result in results:
            assert isinstance(result, DatasetMetadata)

    async def test_check_accessibility_returns_info(self):
        """Test that check_accessibility returns AccessibilityInfo."""
        source = ArrayExpressSource()
        info = await source.check_accessibility("test_study_id")
        assert isinstance(info, AccessibilityInfo)


@pytest.mark.asyncio
class TestPubMedSource:
    """Test PubMed data source connector."""

    async def test_search_returns_list(self):
        """Test that search returns a list."""
        source = PubMedSource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["single cell", "lung"],
            tissue="lung",
        )
        assert isinstance(results, list)
        for result in results:
            assert isinstance(result, DatasetMetadata)

    async def test_check_accessibility_returns_info(self):
        """Test that check_accessibility returns AccessibilityInfo."""
        source = PubMedSource()
        info = await source.check_accessibility("test_dataset_id")
        assert isinstance(info, AccessibilityInfo)


@pytest.mark.asyncio
class TestDataSourceInterface:
    """Test that all sources implement the DataSource interface correctly."""

    @pytest.mark.parametrize(
        "source_class",
        [
            GEOSource,
            CELLxGENESource,
            HCASource,
            SingleCellPortalSource,
            ArrayExpressSource,
            PubMedSource,
        ],
    )
    async def test_all_sources_have_search_method(self, source_class):
        """Test that all sources implement search method."""
        source = source_class()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["test"],
        )
        assert isinstance(results, list)

    @pytest.mark.parametrize(
        "source_class",
        [
            GEOSource,
            CELLxGENESource,
            HCASource,
            SingleCellPortalSource,
            ArrayExpressSource,
            PubMedSource,
        ],
    )
    async def test_all_sources_have_check_accessibility_method(self, source_class):
        """Test that all sources implement check_accessibility method."""
        source = source_class()
        info = await source.check_accessibility("test_id")
        assert isinstance(info, AccessibilityInfo)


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

    async def test_cellxgene_search_real(self):
        """Test CELLxGENE search with real API call."""
        source = CELLxGENESource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["lung"],
        )
        assert isinstance(results, list)
        if results:
            result = results[0]
            assert result.dataset_id
            assert result.source == "cellxgene"

    async def test_pubmed_search_real(self):
        """Test PubMed search with real API call."""
        source = PubMedSource()
        results = await source.search(
            data_type="scRNA-seq",
            keywords=["single cell", "RNA"],
        )
        assert isinstance(results, list)
        # PubMed may return results if papers mention GEO/SRA accessions
        if results:
            result = results[0]
            assert result.dataset_id
            assert result.source == "pubmed"
            assert result.publication_pmid
