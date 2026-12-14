"""Application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env into os.environ so provider SDKs (e.g. GOOGLE_API_KEY) also see it.
load_dotenv()


class Settings(BaseSettings):
    """Typed runtime configuration for the Talent Market Scout Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings
    fast_model: str = "gemini-3.5-flash-lite"
    brief_model: str = "gemini-3.5-flash-lite"
    fallback_model: str = ""

    # Free-tier rate-limit controls
    max_concurrency: int = 2
    llm_min_delay_seconds: float = 0.5

    # Adzuna API credentials
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""

    # Agent behaviour limits
    default_country: str = "in"
    target_postings: int = 100
    min_postings: int = 15
    max_retries: int = 2
    batch_size: int = 50
    max_tool_calls_per_fetch: int = 8
    enable_plan_approval: bool = False

    # Local dev cache directory for API responses
    cache_dir: Path = Path(".cache")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance so .env is parsed once per process."""
    return Settings()
