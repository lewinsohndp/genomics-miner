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
            provider: Provider name (ollama, openai, anthropic)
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
        return None

    def _setup_api_key(self) -> None:
        """Set up API key as environment variable for LiteLLM."""
        if self.api_key:
            if self.provider == "openai":
                os.environ["OPENAI_API_KEY"] = self.api_key
            elif self.provider == "anthropic":
                os.environ["ANTHROPIC_API_KEY"] = self.api_key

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
