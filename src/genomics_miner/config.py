"""Configuration settings for the Genomics Miner application."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM Provider Configuration
    search_llm_provider: str = "ollama"
    search_llm_model: str = "llama3"
    screen_llm_provider: str = "ollama"
    screen_llm_model: str = "llama3"
    rank_llm_provider: str = "openai"
    rank_llm_model: str = "gpt-4o-mini"

    # API Keys (optional, only needed for cloud providers)
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    # NCBI Configuration (required for PubMed/GEO)
    ncbi_email: str = "your@email.com"
    ncbi_api_key: str = ""

    # Data Source Toggles
    enable_geo: bool = True
    enable_cellxgene: bool = True
    enable_scp: bool = True
    enable_hca: bool = True
    enable_arrayexpress: bool = True


# Global settings instance
settings = Settings()
