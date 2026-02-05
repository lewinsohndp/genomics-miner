"""Basic tests to verify project structure."""

import pytest
from genomics_miner.config import Settings


def test_settings_load():
    """Test that settings can be loaded."""
    settings = Settings()
    assert settings.search_llm_provider in ["ollama", "openai", "anthropic", "gemini"]


def test_imports():
    """Test that main modules can be imported."""
    from genomics_miner.agents import LLMProvider
    from genomics_miner.models import DatasetMetadata, SearchQuery, RankedResult
    from genomics_miner.sources import DataSource

    assert LLMProvider is not None
    assert DatasetMetadata is not None
    assert SearchQuery is not None
    assert RankedResult is not None
    assert DataSource is not None
