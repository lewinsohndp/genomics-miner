"""LLM provider abstraction using LiteLLM."""

from litellm import completion


class LLMProvider:
    """Unified interface for local and cloud LLM providers using LiteLLM."""

    def __init__(self, provider: str = "ollama", model: str = "llama3"):
        """
        Initialize LLM provider.

        Args:
            provider: Provider name (ollama, openai, anthropic)
            model: Model name (depends on provider)
        """
        self.provider = provider
        self.model = model if provider == "ollama" else f"{provider}/{model}"

    def complete(self, messages: list[dict], **kwargs) -> str:
        """
        Generate completion from messages.

        Args:
            messages: List of message dicts with 'role' and 'content'
            **kwargs: Additional arguments to pass to LiteLLM

        Returns:
            Generated completion text
        """
        response = completion(model=self.model, messages=messages, **kwargs)
        return response.choices[0].message.content

    async def acomplete(self, messages: list[dict], **kwargs) -> str:
        """
        Async version of complete.

        Args:
            messages: List of message dicts with 'role' and 'content'
            **kwargs: Additional arguments to pass to LiteLLM

        Returns:
            Generated completion text
        """
        response = await completion(model=self.model, messages=messages, **kwargs)
        return response.choices[0].message.content
