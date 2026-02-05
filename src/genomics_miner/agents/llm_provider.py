"""LLM provider abstraction using LiteLLM."""

import os
from typing import Any

import httpx
from litellm import acompletion, completion

from genomics_miner.config import settings


class LLMProvider:
    """Unified interface for local and cloud LLM providers using LiteLLM."""

    def __init__(
        self,
        provider: str = "ollama",
        model: str = "llama3",
        api_key: str | None = None,
    ):
        """
        Initialize LLM provider.

        Args:
            provider: Provider name (ollama, openai, anthropic, gemini)
            model: Model name (depends on provider)
            api_key: Optional API key (if not provided, uses config settings)
        """
        self.provider = provider
        self.model = self._format_model_name(provider, model)
        self.api_key = api_key or self._get_api_key(provider)
        self._setup_api_key()

    def _format_model_name(self, provider: str, model: str) -> str:
        """
        Format model name based on provider.

        Args:
            provider: Provider name
            model: Model name

        Returns:
            Formatted model name for LiteLLM
        """
        if provider == "ollama":
            return model
        elif provider == "openai":
            return f"openai/{model}"
        elif provider == "anthropic":
            return f"anthropic/{model}"
        elif provider == "gemini":
            return f"gemini/{model}"
        else:
            # For other providers, assume format is provider/model
            return f"{provider}/{model}"

    def _get_api_key(self, provider: str) -> str | None:
        """
        Get API key from config settings.

        Args:
            provider: Provider name

        Returns:
            API key or None if not needed/available
        """
        if provider == "openai":
            return settings.openai_api_key or None
        elif provider == "anthropic":
            return settings.anthropic_api_key or None
        elif provider == "gemini":
            return settings.gemini_api_key or None
        return None

    def _setup_api_key(self) -> None:
        """Set up API key as environment variable for LiteLLM."""
        if self.api_key:
            if self.provider == "openai":
                os.environ["OPENAI_API_KEY"] = self.api_key
            elif self.provider == "anthropic":
                os.environ["ANTHROPIC_API_KEY"] = self.api_key
            elif self.provider == "gemini":
                os.environ["GEMINI_API_KEY"] = self.api_key

    def complete(
        self, messages: list[dict[str, str]], **kwargs: Any
    ) -> str:
        """
        Generate completion from messages (synchronous).

        Args:
            messages: List of message dicts with 'role' and 'content'
            **kwargs: Additional arguments to pass to LiteLLM

        Returns:
            Generated completion text

        Raises:
            Exception: If LLM call fails
        """
        try:
            response = completion(
                model=self.model,
                messages=messages,
                api_key=self.api_key,
                **kwargs,
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(
                f"LLM completion failed for {self.provider}/{self.model}: {str(e)}"
            ) from e

    async def acomplete(
        self, messages: list[dict[str, str]], **kwargs: Any
    ) -> str:
        """
        Async version of complete.

        Args:
            messages: List of message dicts with 'role' and 'content'
            **kwargs: Additional arguments to pass to LiteLLM

        Returns:
            Generated completion text

        Raises:
            Exception: If LLM call fails
        """
        try:
            response = await acompletion(
                model=self.model,
                messages=messages,
                api_key=self.api_key,
                **kwargs,
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(
                f"Async LLM completion failed for {self.provider}/{self.model}: {str(e)}"
            ) from e


def validate_llm_provider(provider: str, model: str) -> tuple[bool, str]:
    """
    Validate that an LLM provider is properly configured and available.
    
    Args:
        provider: Provider name (ollama, openai, anthropic)
        model: Model name
        
    Returns:
        Tuple of (is_valid, error_message)
        - is_valid: True if provider is available, False otherwise
        - error_message: Empty string if valid, descriptive error message if not
    """
    if provider == "ollama":
        # Check if Ollama is running by trying to connect to its API
        try:
            response = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
            if response.status_code == 200:
                # Check if the model is available
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                if model not in model_names:
                    return False, (
                        f"Ollama is running but model '{model}' is not installed. "
                        f"Available models: {', '.join(model_names[:5]) if model_names else 'none'}. "
                        f"Install it with: ollama pull {model}"
                    )
                return True, ""
            else:
                return False, f"Ollama API returned status {response.status_code}"
        except httpx.ConnectError:
            return False, (
                "Ollama is not running. Please start Ollama first:\n"
                "  - Install: https://ollama.ai/\n"
                "  - Start: ollama serve\n"
                "  - Pull model: ollama pull llama3"
            )
        except httpx.TimeoutException:
            return False, "Ollama connection timed out. Is Ollama running?"
        except Exception as e:
            return False, f"Error checking Ollama: {str(e)}"
    
    elif provider == "openai":
        api_key = settings.openai_api_key
        if not api_key or api_key.strip() == "":
            return False, (
                "OpenAI API key is not configured. "
                "Please set OPENAI_API_KEY in your .env file or environment variables."
            )
        # Try a simple validation call (we'll catch errors in actual usage)
        return True, ""
    
    elif provider == "anthropic":
        api_key = settings.anthropic_api_key
        if not api_key or api_key.strip() == "":
            return False, (
                "Anthropic API key is not configured. "
                "Please set ANTHROPIC_API_KEY in your .env file or environment variables."
            )
        return True, ""
    
    else:
        return False, f"Unknown LLM provider: {provider}"


async def validate_llm_provider_async(provider: str, model: str) -> tuple[bool, str]:
    """
    Async version of validate_llm_provider.
    
    Args:
        provider: Provider name (ollama, openai, anthropic)
        model: Model name
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if provider == "ollama":
        # Check if Ollama is running by trying to connect to its API
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                response = await client.get("http://localhost:11434/api/tags")
                if response.status_code == 200:
                    # Check if the model is available
                    models = response.json().get("models", [])
                    model_names = [m.get("name", "") for m in models]
                    if model not in model_names:
                        return False, (
                            f"Ollama is running but model '{model}' is not installed. "
                            f"Available models: {', '.join(model_names[:5]) if model_names else 'none'}. "
                            f"Install it with: ollama pull {model}"
                        )
                    return True, ""
                else:
                    return False, f"Ollama API returned status {response.status_code}"
        except httpx.ConnectError:
            return False, (
                "Ollama is not running. Please start Ollama first:\n"
                "  - Install: https://ollama.ai/\n"
                "  - Start: ollama serve\n"
                "  - Pull model: ollama pull llama3"
            )
        except httpx.TimeoutException:
            return False, "Ollama connection timed out. Is Ollama running?"
        except Exception as e:
            return False, f"Error checking Ollama: {str(e)}"
    
    elif provider == "openai":
        api_key = settings.openai_api_key
        if not api_key or api_key.strip() == "":
            return False, (
                "OpenAI API key is not configured. "
                "Please set OPENAI_API_KEY in your .env file or environment variables."
            )
        return True, ""
    
    elif provider == "anthropic":
        api_key = settings.anthropic_api_key
        if not api_key or api_key.strip() == "":
            return False, (
                "Anthropic API key is not configured. "
                "Please set ANTHROPIC_API_KEY in your .env file or environment variables."
            )
        return True, ""
    
    else:
        return False, f"Unknown LLM provider: {provider}"
