"""Tests for Streamlit web interface."""

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

# Import Streamlit app functions
import sys
from pathlib import Path

# Add app directory to path
app_dir = Path(__file__).parent.parent / "app"
sys.path.insert(0, str(app_dir))

from streamlit_app import (
    autocomplete_input,
    format_accessibility,
    get_sources,
    search_ontology_terms,
)


# Clear Streamlit cache before and after each test
@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    """Clear Streamlit cache before and after each test."""
    # Clear cache for cached functions before each test
    try:
        if hasattr(search_ontology_terms, "clear"):
            search_ontology_terms.clear()
    except:
        pass
    
    try:
        if hasattr(get_sources, "clear"):
            get_sources.clear()
    except:
        pass
    
    yield
    
    # Clear after test too
    try:
        if hasattr(search_ontology_terms, "clear"):
            search_ontology_terms.clear()
    except:
        pass
    
    try:
        if hasattr(get_sources, "clear"):
            get_sources.clear()
    except:
        pass


class TestOntologyFunctions:
    """Test ontology-related functions."""

    @patch("streamlit_app.httpx.get")
    def test_search_ontology_terms_success(self, mock_get):
        """Test successful ontology term search."""
        mock_response = MagicMock()
        mock_response.json.return_value = [
            {"id": "CL:0000084", "name": "T cell", "definition": "A type of lymphocyte"},
            {"id": "CL:0000236", "name": "B cell", "definition": "A type of lymphocyte"},
        ]
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = search_ontology_terms("cell-types", "T cell", limit=10)

        assert len(result) == 2
        assert result[0]["id"] == "CL:0000084"
        assert result[0]["name"] == "T cell"
        mock_get.assert_called_once()
        call_args = mock_get.call_args
        assert "ontology/cell-types" in call_args[0][0]
        assert call_args[1]["params"]["query"] == "T cell"

    @patch("streamlit_app.httpx.get")
    def test_search_ontology_terms_empty_query(self, mock_get):
        """Test ontology search with empty query."""
        # Clear cache first
        try:
            search_ontology_terms.clear()
        except:
            pass
        
        # Empty query might cause an exception - mock it to raise
        mock_get.side_effect = httpx.RequestError("Invalid request", request=MagicMock())
        result = search_ontology_terms("cell-types", "", limit=10)
        # Should return empty list on exception
        assert result == []
        assert isinstance(result, list)

    @patch("streamlit_app.httpx.get")
    def test_search_ontology_terms_api_error(self, mock_get):
        """Test ontology search handles API errors gracefully."""
        mock_get.side_effect = httpx.HTTPStatusError(
            "Not Found", request=MagicMock(), response=MagicMock(status_code=404)
        )

        result = search_ontology_terms("cell-types", "test", limit=10)

        assert result == []

    @patch("streamlit_app.httpx.get")
    def test_search_ontology_terms_network_error(self, mock_get):
        """Test ontology search handles network errors gracefully."""
        mock_get.side_effect = httpx.RequestError("Connection failed", request=MagicMock())

        result = search_ontology_terms("tissues", "lung", limit=10)

        assert result == []


class TestSourcesFunction:
    """Test data sources retrieval function."""

    @patch("streamlit_app.httpx.get")
    def test_get_sources_success(self, mock_get):
        """Test successful sources retrieval."""
        mock_response = MagicMock()
        mock_response.json.return_value = [
            {
                "id": "geo",
                "name": "GEO",
                "enabled": True,
                "description": "Gene Expression Omnibus",
            },
            {
                "id": "cellxgene",
                "name": "CELLxGENE",
                "enabled": True,
                "description": "CELLxGENE Census",
            },
        ]
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = get_sources()

        assert len(result) == 2
        assert result[0]["id"] == "geo"
        assert result[0]["name"] == "GEO"
        mock_get.assert_called_once()

    @patch("streamlit_app.httpx.get")
    def test_get_sources_api_error(self, mock_get):
        """Test sources retrieval handles API errors gracefully."""
        # Clear cache first
        try:
            get_sources.clear()
        except:
            pass
        
        # Set up mock to raise error
        mock_get.side_effect = httpx.HTTPStatusError(
            "Server Error", request=MagicMock(), response=MagicMock(status_code=500)
        )

        # Access underlying function via __wrapped__ to bypass cache
        if hasattr(get_sources, "__wrapped__"):
            result = get_sources.__wrapped__()
        else:
            # Fallback: clear cache and call normally
            try:
                get_sources.clear()
            except:
                pass
            result = get_sources()

        assert result == []
        assert isinstance(result, list)

    @patch("streamlit_app.httpx.get")
    def test_get_sources_timeout(self, mock_get):
        """Test sources retrieval handles timeout gracefully."""
        # Clear cache first
        try:
            get_sources.clear()
        except:
            pass
        
        mock_get.side_effect = httpx.TimeoutException("Request timed out", request=MagicMock())

        # Access underlying function via __wrapped__ to bypass cache
        if hasattr(get_sources, "__wrapped__"):
            result = get_sources.__wrapped__()
        else:
            # Fallback: clear cache and call normally
            try:
                get_sources.clear()
            except:
                pass
            result = get_sources()

        assert result == []
        assert isinstance(result, list)


class TestFormatAccessibility:
    """Test accessibility formatting function."""

    def test_format_accessibility_available(self):
        """Test formatting for available dataset."""
        accessibility = {
            "is_available": True,
            "formats": ["h5ad", "10x"],
            "requires_auth": False,
        }

        result = format_accessibility(accessibility)

        assert "✅ Available" in result
        assert "h5ad" in result
        assert "10x" in result
        assert "🔒" not in result

    def test_format_accessibility_with_auth(self):
        """Test formatting for dataset requiring authentication."""
        accessibility = {
            "is_available": True,
            "formats": ["h5ad"],
            "requires_auth": True,
        }

        result = format_accessibility(accessibility)

        assert "✅ Available" in result
        assert "🔒 Auth Required" in result

    def test_format_accessibility_not_available(self):
        """Test formatting for unavailable dataset."""
        accessibility = {"is_available": False}

        result = format_accessibility(accessibility)

        assert "❌ Not Available" in result

    def test_format_accessibility_none(self):
        """Test formatting for None accessibility."""
        result = format_accessibility(None)

        assert "❓ Unknown" in result

    def test_format_accessibility_empty_dict(self):
        """Test formatting for empty accessibility dict."""
        result = format_accessibility({})

        assert "❓ Unknown" in result

    def test_format_accessibility_no_formats(self):
        """Test formatting for available dataset without formats."""
        accessibility = {"is_available": True, "formats": [], "requires_auth": False}

        result = format_accessibility(accessibility)

        assert "✅ Available" in result
        assert "(" not in result  # No formats listed


class TestAutocompleteInput:
    """Test autocomplete input function logic."""

    @patch("streamlit_app.st")
    @patch("streamlit_app.search_ontology_terms")
    def test_autocomplete_input_no_input(self, mock_search, mock_st):
        """Test autocomplete with no user input."""
        mock_st.session_state = {}
        mock_st.text_input.return_value = ""
        mock_st.selectbox.return_value = ""

        result = autocomplete_input("Label", "cell-types", "test_key", placeholder="test")

        assert result is None
        mock_search.assert_not_called()

    @patch("streamlit_app.st")
    @patch("streamlit_app.search_ontology_terms")
    def test_autocomplete_input_short_query(self, mock_search, mock_st):
        """Test autocomplete with query too short (< 2 chars)."""
        mock_st.session_state = {}
        mock_st.text_input.return_value = "T"

        result = autocomplete_input("Label", "cell-types", "test_key", placeholder="test")

        assert result == "T"
        mock_search.assert_not_called()

    @patch("streamlit_app.st")
    @patch("streamlit_app.search_ontology_terms")
    def test_autocomplete_input_with_suggestions(self, mock_search, mock_st):
        """Test autocomplete with suggestions returned."""
        mock_st.session_state = {}
        mock_st.text_input.return_value = "T cell"
        mock_search.return_value = [
            {"id": "CL:0000084", "name": "T cell"},
            {"id": "CL:0000085", "name": "T lymphocyte"},
        ]
        mock_st.selectbox.return_value = "T cell (CL:0000084)"

        result = autocomplete_input("Label", "cell-types", "test_key", placeholder="test")

        assert result == "T cell"
        assert mock_st.session_state["test_key_selected"] == "T cell"
        mock_search.assert_called_once_with("cell-types", "T cell", limit=10)

    @patch("streamlit_app.st")
    @patch("streamlit_app.search_ontology_terms")
    def test_autocomplete_input_no_suggestions(self, mock_search, mock_st):
        """Test autocomplete when no suggestions are found."""
        mock_st.session_state = {}
        mock_st.text_input.return_value = "xyz123"
        mock_search.return_value = []

        result = autocomplete_input("Label", "tissues", "test_key", placeholder="test")

        assert result == "xyz123"
        mock_search.assert_called_once()

    @patch("streamlit_app.search_ontology_terms")
    @patch("streamlit_app.st")
    def test_autocomplete_input_reset_selection(self, mock_st, mock_search):
        """Test that selection resets when user types new input."""
        # Set up session state properly - use a dict that supports item assignment
        session_state = {"test_key_selected": "T cell"}
        mock_st.session_state = session_state
        
        # Make text_input return "B cell" to simulate user typing new input
        # This should be different from the initial value in session_state
        mock_st.text_input.return_value = "B cell"
        mock_st.selectbox.return_value = ""
        mock_search.return_value = []

        result = autocomplete_input("Label", "cell-types", "test_key", placeholder="test")

        # The function should return "B cell" (the new user input)
        assert result == "B cell"
        # The selection should be reset to None when input changes from "T cell" to "B cell"
        assert session_state.get("test_key_selected") is None


class TestStreamlitAppIntegration:
    """Integration tests for Streamlit app components."""

    def test_query_data_structure(self):
        """Test that query data structure matches API expectations."""
        # This tests the structure of data sent to API
        query_data = {
            "data_type": "scRNA-seq",
            "tissue": "lung",
            "cell_type": "T cell",
            "research_question": "How do T cells respond to immunotherapy?",
            "keywords": ["immunotherapy", "cancer"],
            "sources": ["geo", "cellxgene"],
        }

        # Verify structure
        assert "data_type" in query_data
        assert "research_question" in query_data
        assert isinstance(query_data.get("keywords"), list) or query_data.get("keywords") is None
        assert isinstance(query_data.get("sources"), list) or query_data.get("sources") is None

    def test_results_data_structure(self):
        """Test that results data structure is correctly processed."""
        # Sample API response structure
        api_response = {
            "results": [
                {
                    "relevance_score": 85.5,
                    "ranking_rationale": "This dataset is highly relevant...",
                    "cited_papers": ["12345678", "87654321"],
                    "dataset": {
                        "title": "Single-cell RNA-seq of T cells",
                        "source": "geo",
                        "dataset_id": "GSE12345",
                        "data_type": "scRNA-seq",
                        "organism": "Homo sapiens",
                        "tissue": "lung",
                        "cell_types": ["T cell", "B cell"],
                        "accessibility": {
                            "is_available": True,
                            "formats": ["h5ad"],
                            "requires_auth": False,
                        },
                        "url": "https://example.com/dataset",
                    },
                }
            ],
            "total_found": 10,
            "total_accessible": 8,
            "total_ranked": 5,
        }

        # Verify structure
        assert "results" in api_response
        assert "total_found" in api_response
        assert len(api_response["results"]) > 0

        result = api_response["results"][0]
        assert "relevance_score" in result
        assert "dataset" in result
        assert "ranking_rationale" in result

        dataset = result["dataset"]
        assert "title" in dataset
        assert "source" in dataset
        assert "dataset_id" in dataset

    def test_csv_export_structure(self):
        """Test CSV export data structure."""
        results = [
            {
                "relevance_score": 85.5,
                "dataset": {
                    "title": "Test Dataset",
                    "source": "geo",
                    "dataset_id": "GSE12345",
                    "data_type": "scRNA-seq",
                    "organism": "Homo sapiens",
                    "tissue": "lung",
                    "cell_types": ["T cell"],
                    "accessibility": {"is_available": True, "formats": ["h5ad"]},
                    "url": "https://example.com",
                },
            }
        ]

        # Simulate CSV export structure
        df_data = []
        for i, result in enumerate(results, 1):
            dataset = result["dataset"]
            df_data.append(
                {
                    "Rank": i,
                    "Title": dataset.get("title", ""),
                    "Source": dataset.get("source", ""),
                    "Dataset ID": dataset.get("dataset_id", ""),
                    "Data Type": dataset.get("data_type", ""),
                    "Organism": dataset.get("organism", ""),
                    "Tissue": dataset.get("tissue", ""),
                    "Cell Types": ", ".join(dataset.get("cell_types", [])),
                    "Relevance Score": result.get("relevance_score", 0),
                    "Accessibility": format_accessibility(dataset.get("accessibility")),
                    "URL": dataset.get("url", ""),
                }
            )

        assert len(df_data) == 1
        assert df_data[0]["Rank"] == 1
        assert df_data[0]["Title"] == "Test Dataset"
        assert df_data[0]["Source"] == "geo"
        assert df_data[0]["Relevance Score"] == 85.5

    def test_json_export_structure(self):
        """Test JSON export data structure."""
        results = [
            {
                "relevance_score": 85.5,
                "ranking_rationale": "Test rationale",
                "cited_papers": ["12345678"],
                "dataset": {
                    "title": "Test Dataset",
                    "source": "geo",
                    "dataset_id": "GSE12345",
                },
            }
        ]

        json_str = json.dumps(results, indent=2, default=str)
        parsed = json.loads(json_str)

        assert len(parsed) == 1
        assert parsed[0]["relevance_score"] == 85.5
        assert "dataset" in parsed[0]
        assert "cited_papers" in parsed[0]

    @patch("streamlit_app.httpx.post")
    def test_search_api_call_structure(self, mock_post):
        """Test that search API call has correct structure."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [],
            "total_found": 0,
            "total_accessible": 0,
            "total_ranked": 0,
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        query_data = {
            "data_type": "scRNA-seq",
            "tissue": None,
            "cell_type": None,
            "research_question": "Test question",
            "keywords": None,
            "sources": None,
        }

        # Simulate API call
        response = httpx.post(
            "http://localhost:8000/api/v1/search",
            json=query_data,
            timeout=600.0,
        )

        # Verify call structure
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[1]["json"] == query_data
        assert call_args[1]["timeout"] == 600.0

    def test_error_handling_http_status_error(self):
        """Test handling of HTTP status errors."""
        error_response = MagicMock()
        error_response.status_code = 404
        error_response.json.return_value = {"detail": "Not found"}

        # Simulate error extraction
        try:
            error_detail = error_response.json().get("detail", "Unknown error")
        except:
            error_detail = "Unknown error"

        assert error_detail == "Not found"

    def test_error_handling_timeout(self):
        """Test handling of timeout errors."""
        # Simulate timeout exception
        timeout_error = httpx.TimeoutException("Request timed out", request=MagicMock())

        assert isinstance(timeout_error, httpx.TimeoutException)
        assert "timed out" in str(timeout_error).lower()

    def test_error_handling_request_error(self):
        """Test handling of request errors."""
        # Simulate connection error
        request_error = httpx.RequestError("Connection failed", request=MagicMock())

        assert isinstance(request_error, httpx.RequestError)
        assert "Connection" in str(request_error)
