"""LLM provider abstraction using LiteLLM."""

import os
from typing import Any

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

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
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

    async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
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


async def validate_llm_provider_async(provider: str, model: str) -> tuple[bool, str | None]:
    """
    Validate LLM provider configuration.

    Checks that:
    - Provider is valid
    - API keys are available for cloud providers
    - Configuration is correct

    Args:
        provider: Provider name (ollama, openai, anthropic, gemini)
        model: Model name

    Returns:
        Tuple of (is_valid: bool, error_message: str | None)
        If valid, returns (True, None)
        If invalid, returns (False, error_message)
    """
    # Validate provider name
    valid_providers = ["ollama", "openai", "anthropic", "gemini"]
    if provider not in valid_providers:
        return False, f"Invalid provider '{provider}'. Must be one of: {', '.join(valid_providers)}"

    # Validate model name is provided
    if not model or not model.strip():
        return False, f"Model name is required for provider '{provider}'"

    # Check API keys for cloud providers
    if provider == "openai":
        api_key = settings.openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return (
                False,
                (
                    "OpenAI API key is required. Set OPENAI_API_KEY environment variable "
                    "or openai_api_key in .env file"
                ),
            )

    elif provider == "anthropic":
        api_key = settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return (
                False,
                (
                    "Anthropic API key is required. Set ANTHROPIC_API_KEY environment variable "
                    "or anthropic_api_key in .env file"
                ),
            )

    elif provider == "gemini":
        api_key = settings.gemini_api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return (
                False,
                (
                    "Gemini API key is required. Set GEMINI_API_KEY environment variable "
                    "or gemini_api_key in .env file"
                ),
            )

    # For Ollama, we don't check if it's running here (that would require a network call)
    # The actual LLM call will fail if Ollama is not available, which is fine

    return True, None
