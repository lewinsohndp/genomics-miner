"""Tests for ontology utilities."""

import pytest
from genomics_miner.ontology import CellOntology, Uberon


def test_cell_ontology_import():
    """Test that CellOntology can be imported and instantiated."""
    cl = CellOntology()
    assert cl is not None


def test_uberon_import():
    """Test that Uberon can be imported and instantiated."""
    uberon = Uberon()
    assert uberon is not None


def test_cell_ontology_search():
    """Test Cell Ontology search functionality."""
    cl = CellOntology()
    
    # Search for a common cell type
    results = cl.search_terms("T cell", limit=5)
    assert isinstance(results, list)
    assert len(results) > 0
    
    # Verify result structure
    for result in results:
        assert "id" in result
        assert "name" in result
        assert "definition" in result
        assert result["id"].startswith("CL:")


def test_cell_ontology_get_term():
    """Test Cell Ontology term lookup by ID."""
    cl = CellOntology()
    
    # Look up a known term (T cell)
    term = cl.get_term("CL:0000084")
    assert term is not None
    assert term["id"] == "CL:0000084"
    assert "name" in term
    assert "definition" in term
    
    # Test with prefix
    term2 = cl.get_term("CL:0000084")
    assert term2["id"] == "CL:0000084"
    
    # Test non-existent term
    term3 = cl.get_term("CL:9999999")
    assert term3 is None


def test_uberon_search():
    """Test UBERON search functionality."""
    uberon = Uberon()
    
    # Search for a common tissue
    results = uberon.search_terms("lung", limit=5)
    assert isinstance(results, list)
    assert len(results) > 0
    
    # Verify result structure
    for result in results:
        assert "id" in result
        assert "name" in result
        assert "definition" in result
        assert result["id"].startswith("UBERON:")


def test_uberon_get_term():
    """Test UBERON term lookup by ID."""
    uberon = Uberon()
    
    # Look up a known term (lung)
    term = uberon.get_term("UBERON:0002048")
    assert term is not None
    assert term["id"] == "UBERON:0002048"
    assert "name" in term
    assert "definition" in term
    
    # Test without prefix
    term2 = uberon.get_term("0002048")
    assert term2 is not None
    assert term2["id"] == "UBERON:0002048"
    
    # Test non-existent term
    term3 = uberon.get_term("UBERON:9999999")
    assert term3 is None
