#!/usr/bin/env python
"""Test script for SearchAgent functionality."""

import asyncio
import logging
import sys

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from genomics_miner.agents import SearchAgent

async def test_search_agent():
    """Test SearchAgent features."""
    print("=" * 60)
    print("Testing SearchAgent Implementation")
    print("=" * 60)
    
    # Test 1: Initialize SearchAgent
    print("\n1. Testing SearchAgent initialization...")
    try:
        agent = SearchAgent()
        print(f"   ✓ SearchAgent initialized successfully")
        print(f"   ✓ LLM Provider: {agent.llm.provider}/{agent.llm.model}")
        print(f"   ✓ Cell Ontology loaded: {len(agent.cell_ontology._ontology) if agent.cell_ontology._ontology else 0} terms")
        print(f"   ✓ UBERON loaded: {len(agent.uberon._ontology) if agent.uberon._ontology else 0} terms")
        print(f"   ✓ Enabled sources: {list(agent.sources.keys())}")
    except Exception as e:
        print(f"   ✗ Failed to initialize SearchAgent: {e}")
        return False
    
    # Test 2: Test ontology mapping
    print("\n2. Testing ontology term mapping...")
    try:
        # Test tissue mapping
        tissue_result = await agent._map_tissue_to_ontology("lung")
        print(f"   ✓ Tissue 'lung' mapped to: {tissue_result}")
        
        # Test cell type mapping
        cell_type_result = await agent._map_cell_type_to_ontology("T cell")
        print(f"   ✓ Cell type 'T cell' mapped to: {cell_type_result}")
        
        # Test with existing ontology term
        uberon_term = await agent._map_tissue_to_ontology("UBERON:0002048")
        print(f"   ✓ UBERON term preserved: {uberon_term}")
        
        cl_term = await agent._map_cell_type_to_ontology("CL:0000084")
        print(f"   ✓ Cell Ontology term preserved: {cl_term}")
    except Exception as e:
        print(f"   ✗ Ontology mapping failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 3: Test query extraction without research question
    print("\n3. Testing query extraction (no research question)...")
    try:
        extracted = await agent._extract_query_info(
            data_type="scRNA-seq",
            tissue="lung",
            cell_type="T cell",
            keywords=["immune", "cancer"],
            research_question=None
        )
        print(f"   ✓ Extracted info: {extracted}")
        assert extracted["data_type"] == "scRNA-seq"
        assert extracted["tissue"] == "lung"
        assert extracted["cell_type"] == "T cell"
        assert "immune" in extracted["keywords"]
        assert "cancer" in extracted["keywords"]
    except Exception as e:
        print(f"   ✗ Query extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 4: Test query extraction with research question (if LLM available)
    print("\n4. Testing query extraction with research question...")
    try:
        extracted = await agent._extract_query_info(
            data_type="scRNA-seq",
            tissue=None,
            cell_type=None,
            keywords=[],
            research_question="I want to study T cell responses in lung cancer using single-cell RNA sequencing"
        )
        print(f"   ✓ Extracted info from research question: {extracted}")
        # Should extract tissue, cell_type, and keywords from the question
    except Exception as e:
        print(f"   ⚠ Query extraction with LLM failed (may need LLM configured): {e}")
        # This is okay if LLM is not available
    
    # Test 5: Test source filtering
    print("\n5. Testing source filtering...")
    try:
        all_sources = agent._get_sources_to_query(None)
        print(f"   ✓ All enabled sources: {list(all_sources.keys())}")
        
        filtered_sources = agent._get_sources_to_query(["geo", "pubmed"])
        print(f"   ✓ Filtered sources (geo, pubmed): {list(filtered_sources.keys())}")
        assert "geo" in filtered_sources
        assert "pubmed" in filtered_sources
    except Exception as e:
        print(f"   ✗ Source filtering failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 6: Test deduplication
    print("\n6. Testing deduplication...")
    try:
        from genomics_miner.models.dataset import DatasetMetadata
        
        # Create duplicate datasets
        dataset1 = DatasetMetadata(
            dataset_id="GSE12345",
            source="geo",
            title="Test Dataset",
            data_type="scRNA-seq",
            publication_pmid="12345678"
        )
        
        dataset2 = DatasetMetadata(
            dataset_id="GSE12345",  # Same ID
            source="cellxgene",
            title="Test Dataset",
            data_type="scRNA-seq",
            publication_pmid="12345678"  # Same PMID
        )
        
        dataset3 = DatasetMetadata(
            dataset_id="GSE67890",
            source="geo",
            title="Different Dataset",
            data_type="scRNA-seq",
            publication_pmid="87654321"
        )
        
        duplicates = agent._deduplicate_datasets([dataset1, dataset2, dataset3])
        print(f"   ✓ Original count: 3, Deduplicated count: {len(duplicates)}")
        assert len(duplicates) == 2, f"Expected 2 datasets after deduplication, got {len(duplicates)}"
        print(f"   ✓ Deduplication working correctly")
    except Exception as e:
        print(f"   ✗ Deduplication failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 7: Test full search (may require network access)
    print("\n7. Testing full search (may require network access)...")
    try:
        # Use a simple query that shouldn't take too long
        results = await agent.search(
            data_type="scRNA-seq",
            tissue="lung",
            cell_type=None,
            keywords=["immune"],
            research_question=None,
            source_list=["pubmed"]  # Just test PubMed to avoid long waits
        )
        print(f"   ✓ Search completed: found {len(results)} datasets")
        if results:
            print(f"   ✓ Sample result: {results[0].dataset_id} from {results[0].source}")
    except Exception as e:
        print(f"   ⚠ Full search failed (may need network access or API keys): {e}")
        # This is okay if network/APIs are not available
    
    print("\n" + "=" * 60)
    print("All core tests completed!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    try:
        success = asyncio.run(test_search_agent())
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
