import httpx

from app.config import Settings
from app.main import create_app


async def test_health_reports_db(client: httpx.AsyncClient) -> None:
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "db": "ok"}


async def test_health_when_db_down() -> None:
    # Port 1 on localhost: nothing listens there, so the connection is refused immediately.
    settings = Settings(
        _env_file=None, llm_provider="fake", database_url="postgresql+asyncpg://x:x@127.0.0.1:1/x"
    )
    transport = httpx.ASGITransport(app=create_app(settings))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.get("/health")
    assert r.status_code == 503
    assert r.json() == {"status": "degraded", "db": "error"}
