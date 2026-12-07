from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from testcontainers.community.postgres import PostgresContainer

from app.config import Settings
from app.db.session import make_engine, make_session_factory
from app.main import create_app

BACKEND_DIR = Path(__file__).resolve().parents[1]


def alembic_config(url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


@pytest.fixture(scope="session")
def pg_url() -> Iterator[str]:
    """One real Postgres+pgvector container for the whole test run, migrated to head."""
    with PostgresContainer("pgvector/pgvector:pg16", driver="asyncpg") as pg:
        url = pg.get_connection_url()
        command.upgrade(alembic_config(url), "head")
        yield url


@pytest.fixture(scope="session")
async def session_factory(pg_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = make_engine(pg_url)
    yield make_session_factory(engine)
    await engine.dispose()


@pytest.fixture
async def clean_db(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[None]:
    yield
    async with session_factory() as s:
        await s.execute(text("TRUNCATE documents, chunks CASCADE"))
        await s.commit()


@pytest.fixture
async def session(
    session_factory: async_sessionmaker[AsyncSession], clean_db: None
) -> AsyncIterator[AsyncSession]:
    async with session_factory() as s:
        yield s


@pytest.fixture
def test_settings(pg_url: str, tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=pg_url,
        llm_provider="fake",
        upload_dir=tmp_path / "uploads",
    )


@pytest.fixture
def upload_dir(test_settings: Settings) -> Path:
    return test_settings.upload_dir


@pytest.fixture
def app(test_settings: Settings) -> FastAPI:
    return create_app(test_settings)


@pytest.fixture
async def client(app: FastAPI, clean_db: None) -> AsyncIterator[httpx.AsyncClient]:
    # ASGITransport calls the app in-process: no server, no ports.
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
