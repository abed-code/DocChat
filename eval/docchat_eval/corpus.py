"""Download the pinned papers and load them into the eval database (never the app's).

    uv run python -m docchat_eval.corpus fetch

Safe to re-run: verified files aren't downloaded again, ready papers aren't re-embedded.
"""

import asyncio
import hashlib
import os
import re
import shutil
import sys
import tempfile
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from app.config import Settings
from app.db.models import Document
from app.db.session import make_engine, make_session_factory
from app.ingest.service import ingest_document
from app.llm import get_embeddings
from sqlalchemy import delete, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

EVAL_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = EVAL_DIR.parent / "backend"
CORPUS_DIR = EVAL_DIR / "corpus"


def load_config() -> dict[str, Any]:
    return tomllib.loads((EVAL_DIR / "corpus.toml").read_text())


def eval_settings() -> Settings:
    """App settings (models, key) from env/.env, but pointed at the eval database.

    The retriever searches every ready document, so the eval corpus gets a database of its own:
    your uploads can't move the eval numbers, and the papers don't show up in your chats.
    Fake embeddings get their own database too, so they never mix with real vectors.
    """
    app = Settings()
    suffix = "_fake" if app.llm_provider == "fake" else ""
    default = make_url(app.database_url).set(database=f"docchat_eval{suffix}")
    url = os.environ.get("EVAL_DATABASE_URL") or default.render_as_string(hide_password=False)
    if make_url(url).database == make_url(app.database_url).database:
        sys.exit("EVAL_DATABASE_URL must point at a different database than DATABASE_URL")
    return Settings(database_url=url)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(papers: list[dict[str, str]]) -> None:
    CORPUS_DIR.mkdir(exist_ok=True)
    for p in papers:
        path = CORPUS_DIR / p["file"]
        if path.exists() and sha256(path) == p["sha256"]:
            continue
        print(f"downloading {p['url']}")
        with urllib.request.urlopen(p["url"], timeout=60) as response:  # URLs are pinned in toml
            path.write_bytes(response.read())
        if sha256(path) != p["sha256"]:
            path.unlink()
            sys.exit(f"{p['file']}: checksum mismatch, refusing to index a different file")


async def ensure_database(url: str) -> None:
    """CREATE DATABASE if missing. Runs from the server's `postgres` db, outside a transaction."""
    target = make_url(url)
    name = target.database or ""
    if not re.fullmatch(r"[a-z0-9_]+", name):  # it goes into SQL as an identifier
        sys.exit(f"unexpected eval database name: {name!r}")
    engine = create_async_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    async with engine.connect() as conn:
        exists = await conn.scalar(
            text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
        )
        if not exists:
            print(f"creating database {name}")
            await conn.execute(text(f'CREATE DATABASE "{name}"'))
    await engine.dispose()


def migrate(url: str) -> None:
    # Same migrations as the app, so the eval DB has exactly the app's schema and indexes.
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")


async def ingest(settings: Settings, papers: list[dict[str, str]]) -> None:
    engine = make_engine(settings.database_url)
    factory = make_session_factory(engine)
    embeddings = get_embeddings(settings)
    wanted = [p["file"] for p in papers]

    async with factory() as s:
        # Keep the DB exactly the corpus: drop failed/half-done papers and anything not listed.
        await s.execute(
            delete(Document).where((Document.status != "ready") | Document.filename.not_in(wanted))
        )
        await s.commit()
        ready = set(await s.scalars(select(Document.filename)))

    with tempfile.TemporaryDirectory() as upload_dir:
        for filename in wanted:
            if filename in ready:
                continue
            print(f"ingesting {filename}")
            async with factory() as s:
                doc = Document(filename=filename, mime_type="application/pdf")
                s.add(doc)
                await s.commit()
            shutil.copy(CORPUS_DIR / filename, Path(upload_dir) / str(doc.id))
            await ingest_document(doc.id, factory, embeddings, Path(upload_dir))
            async with factory() as s:
                done = await s.get(Document, doc.id)
                if done is None or done.status != "ready":
                    sys.exit(f"{filename}: ingestion failed: {done and done.error}")
    await engine.dispose()


async def count_ready(settings: Settings) -> int:
    engine = make_engine(settings.database_url)
    async with make_session_factory(engine)() as s:
        n = await s.scalar(select(func.count()).where(Document.status == "ready"))
    await engine.dispose()
    return n or 0


def main() -> None:
    if sys.argv[1:] != ["fetch"]:
        sys.exit("usage: python -m docchat_eval.corpus fetch")
    papers = load_config()["papers"]
    settings = eval_settings()
    fetch(papers)
    asyncio.run(ensure_database(settings.database_url))
    migrate(settings.database_url)  # alembic runs its own event loop, so not inside ours
    asyncio.run(ingest(settings, papers))
    print(f"eval corpus ready: {len(papers)} papers in {make_url(settings.database_url).database}")


if __name__ == "__main__":
    main()
