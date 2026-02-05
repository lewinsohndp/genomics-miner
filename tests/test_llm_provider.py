"""Tests for LLM provider abstraction."""

import os

import pytest

from genomics_miner.agents.llm_provider import LLMProvider
from genomics_miner.config import settings


def test_llm_provider_initialization_ollama():
    """Test LLMProvider initialization with Ollama."""
    provider = LLMProvider(provider="ollama", model="llama3")
    assert provider.provider == "ollama"
    assert provider.model == "llama3"
    assert provider.api_key is None


def test_llm_provider_initialization_openai():
    """Test LLMProvider initialization with OpenAI."""
    provider = LLMProvider(provider="openai", model="gpt-4o-mini", api_key="test-key")
    assert provider.provider == "openai"
    assert provider.model == "openai/gpt-4o-mini"
    assert provider.api_key == "test-key"


def test_llm_provider_initialization_anthropic():
    """Test LLMProvider initialization with Anthropic."""
    provider = LLMProvider(provider="anthropic", model="claude-3-haiku-20240307", api_key="test-key")
    assert provider.provider == "anthropic"
    assert provider.model == "anthropic/claude-3-haiku-20240307"
    assert provider.api_key == "test-key"


def test_llm_provider_initialization_gemini():
    """Test LLMProvider initialization with Gemini."""
    provider = LLMProvider(provider="gemini", model="gemini-pro", api_key="test-key")
    assert provider.provider == "gemini"
    assert provider.model == "gemini/gemini-pro"
    assert provider.api_key == "test-key"


def test_llm_provider_model_formatting():
    """Test that model names are formatted correctly for different providers."""
    # Ollama doesn't need prefix
    ollama_provider = LLMProvider(provider="ollama", model="mistral")
    assert ollama_provider.model == "mistral"

    # OpenAI needs prefix
    openai_provider = LLMProvider(provider="openai", model="gpt-4", api_key="test")
    assert openai_provider.model == "openai/gpt-4"

    # Anthropic needs prefix
    anthropic_provider = LLMProvider(provider="anthropic", model="claude-3-opus", api_key="test")
    assert anthropic_provider.model == "anthropic/claude-3-opus"

    # Gemini needs prefix
    gemini_provider = LLMProvider(provider="gemini", model="gemini-pro", api_key="test")
    assert gemini_provider.model == "gemini/gemini-pro"


def test_llm_provider_api_key_setup():
    """Test that API keys are set up correctly in environment."""
    # Save original values
    original_openai_key = os.environ.get("OPENAI_API_KEY")
    original_anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    original_gemini_key = os.environ.get("GEMINI_API_KEY")

    try:
        # Test OpenAI key setup
        if "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]
        provider = LLMProvider(provider="openai", model="gpt-4o-mini", api_key="test-openai-key")
        assert os.environ.get("OPENAI_API_KEY") == "test-openai-key"

        # Test Anthropic key setup
        if "ANTHROPIC_API_KEY" in os.environ:
            del os.environ["ANTHROPIC_API_KEY"]
        provider = LLMProvider(provider="anthropic", model="claude-3-haiku", api_key="test-anthropic-key")
        assert os.environ.get("ANTHROPIC_API_KEY") == "test-anthropic-key"

        # Test Gemini key setup
        if "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]
        provider = LLMProvider(provider="gemini", model="gemini-pro", api_key="test-gemini-key")
        assert os.environ.get("GEMINI_API_KEY") == "test-gemini-key"
    finally:
        # Restore original values
        if original_openai_key:
            os.environ["OPENAI_API_KEY"] = original_openai_key
        elif "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]

        if original_anthropic_key:
            os.environ["ANTHROPIC_API_KEY"] = original_anthropic_key
        elif "ANTHROPIC_API_KEY" in os.environ:
            del os.environ["ANTHROPIC_API_KEY"]

        if original_gemini_key:
            os.environ["GEMINI_API_KEY"] = original_gemini_key
        elif "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]


@pytest.mark.asyncio
async def test_llm_provider_async_interface():
    """Test that async interface exists and has correct signature."""
    provider = LLMProvider(provider="ollama", model="llama3")
    
    # Verify async method exists
    assert hasattr(provider, "acomplete")
    assert callable(provider.acomplete)
    
    # Note: We don't actually call the LLM here to avoid requiring
    # Ollama to be running or API keys. This is just a structure test.


def test_llm_provider_sync_interface():
    """Test that sync interface exists and has correct signature."""
    provider = LLMProvider(provider="ollama", model="llama3")
    
    # Verify sync method exists
    assert hasattr(provider, "complete")
    assert callable(provider.complete)


def test_llm_provider_gemini_config_integration():
    """Test that Gemini provider can use API key from config settings."""
    # Save original config value
    original_gemini_key = settings.gemini_api_key
    
    try:
        # Temporarily set config value
        settings.gemini_api_key = "config-gemini-key"
        
        # Create provider without explicit API key - should use config
        provider = LLMProvider(provider="gemini", model="gemini-pro")
        
        # Verify it uses the config key
        assert provider.api_key == "config-gemini-key"
        assert provider.provider == "gemini"
        assert provider.model == "gemini/gemini-pro"
        
        # Verify environment variable is set
        assert os.environ.get("GEMINI_API_KEY") == "config-gemini-key"
    finally:
        # Restore original config value
        settings.gemini_api_key = original_gemini_key
        # Clean up environment variable
        if "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]
