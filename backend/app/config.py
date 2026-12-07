from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All config comes from env vars (or .env). Field `database_url` <- env `DATABASE_URL`."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://docchat:docchat@localhost:5432/docchat"

    llm_provider: Literal["openai", "fake"] = "openai"
    openai_api_key: SecretStr | None = None  # SecretStr hides the key in logs and reprs
    answer_model: str = "gpt-4.1-mini"
    fast_model: str = "gpt-4.1-nano"
    embedding_model: str = "text-embedding-3-small"

    upload_dir: Path = Path("./data/uploads")

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
