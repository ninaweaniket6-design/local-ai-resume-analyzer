"""Application configuration powered by Pydantic Settings."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables or .env."""

    app_title: str = "Local AI Resume Analyzer"
    app_version: str = "1.0.0"
    max_file_size_mb: int = 10

    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "llama3.1:8b"
    ollama_embed_model: str = "nomic-embed-text"

    chunk_size: int = 500
    chunk_overlap: int = 75
    retrieval_k: int = 5
    use_hybrid_retrieval: bool = True
    llm_temperature: float = 0.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
