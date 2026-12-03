"""
App settings.

All settings are read from environment variables (or the .env file),
so passwords and API keys are never written in the code.
"""

from functools import cached_property
from zoneinfo import ZoneInfo

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- Connections ---
    # e.g. postgresql+psycopg2://user:pass@localhost:5434/db
    database_url: str
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None  # only needed for Qdrant Cloud
    qdrant_collection: str = "documents"

    # --- Gemini ---
    gemini_api_key: str
    chat_model: str = "gemini-3.8-flash"
    # Tried in order when the main model is overloaded (comma separated)
    chat_fallback_models: str = "gemini-3.6-flash,gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    # Gemini can shorten its vectors. 768 numbers per chunk is plenty for
    # search and uses a quarter of the space of the full 3072.
    embedding_dimensions: int = 768

    # --- Ingestion ---
    max_upload_mb: int = 10
    default_chunk_size: int = 1000  # characters
    default_chunk_overlap: int = 200  # characters

    # --- RAG chat ---
    retrieval_top_k: int = 4  # how many chunks we give the LLM as context
    chat_history_messages: int = 20  # how many past messages we keep per session
    chat_session_ttl_seconds: int = 60 * 60 * 24  # forget a chat after 1 day idle

    # Used to turn "tomorrow" into a real date for bookings
    timezone: str = "Asia/Kathmandu"

    log_level: str = "INFO"

    # extra="ignore" skips variables we don't use here (like POSTGRES_USER)
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("database_url")
    @classmethod
    def fix_postgres_prefix(cls, value: str) -> str:
        # Hosting sites often give "postgres://..." with no driver name.
        # We install psycopg2, so we name that driver explicitly.
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg2://" + value[len(prefix):]
        return value

    @cached_property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @property
    def chat_models(self) -> list[str]:
        """Main model first, then the fallbacks."""
        fallbacks = [m.strip() for m in self.chat_fallback_models.split(",") if m.strip()]
        return [self.chat_model, *[m for m in fallbacks if m != self.chat_model]]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


# One settings object that the rest of the app imports
settings = Settings()
