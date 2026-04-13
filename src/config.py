"""
config.py — Pydantic Settings for the Azure AI Chatbot.

All values are loaded from environment variables (with .env file support).
No secrets are hard-coded here; sensitive values are injected at runtime
via environment variables written by post-deploy.sh.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve .env relative to this file so the app works regardless of cwd
_ENV_FILE = Path(__file__).parent.parent / ".env"


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Azure OpenAI ─────────────────────────────────────────────────────────
    azure_openai_endpoint: str
    """Full endpoint URL, e.g. https://oai-aichatbot.openai.azure.com/"""

    azure_openai_deployment: str
    """Name of the chat model deployment, e.g. gpt-4o"""

    azure_openai_api_version: str = "2024-08-01-preview"
    """API version for Azure OpenAI chat completions."""

    azure_openai_embedding_deployment: str = "text-embedding-3-large"
    """Deployment name used for generating query/document embeddings."""

    azure_openai_embedding_dimensions: int = 1536
    """Dimension size of the embedding model output."""

    # ── Azure AI Search ───────────────────────────────────────────────────────
    azure_search_endpoint: str
    """Search service endpoint, e.g. https://srch-aichatbot.search.windows.net"""

    azure_search_index_name: str
    """Name of the knowledge index to query."""

    azure_search_key: str | None = None
    """Optional API key for Azure AI Search. When set, used instead of RBAC."""

    # ── Azure AI Content Safety ───────────────────────────────────────────────
    azure_content_safety_endpoint: str
    """Content Safety endpoint, e.g. https://cs-aichatbot.cognitiveservices.azure.com/"""

    # ── Azure AI Foundry ──────────────────────────────────────────────────────
    azure_ai_foundry_project_endpoint: str | None = None
    """Optional AI Foundry project endpoint for project-based connections."""

    # ── Feature Flags ────────────────────────────────────────────────────────
    prompt_shield_enabled: bool = True
    """Enable/disable the Prompt Shield content safety gate."""

    search_enabled: bool = True
    """Enable/disable RAG retrieval from Azure AI Search."""

    # ── Search Tuning ────────────────────────────────────────────────────────
    search_top_k: int = 5
    """Number of documents to retrieve from search."""

    search_semantic_config_name: str = "default"
    """Name of the semantic configuration defined in the search index."""

    # ── CORS ─────────────────────────────────────────────────────────────────
    cors_allowed_origins: list[str] = ["*"]
    """List of allowed CORS origins. Restrict in production."""


# Singleton instance used across the application
settings = Settings()
