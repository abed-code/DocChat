import pytest

from app.config import Settings


def test_settings_read_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@h/db")
    s = Settings(_env_file=None)
    assert s.llm_provider == "fake"
    assert s.database_url == "postgresql+asyncpg://u:p@h/db"
    assert s.embedding_model == "text-embedding-3-small"


def test_invalid_provider_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError):
        Settings(_env_file=None)
