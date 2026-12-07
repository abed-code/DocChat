import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api import chat, documents
from app.config import Settings, get_settings
from app.db.session import make_engine, make_session_factory
from app.llm import get_chat_model, get_embeddings

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    # Creating the engine doesn't connect yet; connections open lazily on first use.
    engine = make_engine(settings.database_url)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await engine.dispose()  # close pooled connections on shutdown

    app = FastAPI(title="DocChat API", lifespan=lifespan)
    app.state.settings = settings
    app.state.session_factory = make_session_factory(engine)
    # Models are built once and kept on app.state; tests can swap them.
    app.state.embeddings = get_embeddings(settings)
    app.state.answer_llm = get_chat_model(settings, "answer")
    app.state.fast_llm = get_chat_model(settings, "fast")
    app.include_router(documents.router)
    app.include_router(chat.router)

    @app.get("/health")
    async def health() -> JSONResponse:
        try:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        except Exception:
            log.exception("health check: database unreachable")
            return JSONResponse({"status": "degraded", "db": "error"}, status_code=503)
        return JSONResponse({"status": "ok", "db": "ok"})

    return app
