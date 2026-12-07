import json
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class SSE:
    event: str
    data: str

    def json(self) -> Any:
        return json.loads(self.data)


def parse_sse(body: str) -> list[SSE]:
    """Split an SSE body into events. Lines may end in \\r\\n (sse-starlette's default)."""
    events = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        fields: dict[str, list[str]] = {}
        for line in block.split("\n"):
            if ":" in line and not line.startswith(":"):  # ":" lines are keep-alive comments
                key, _, value = line.partition(":")
                fields.setdefault(key, []).append(value.removeprefix(" "))
        if "event" in fields:
            events.append(SSE(event=fields["event"][0], data="\n".join(fields.get("data", []))))
    return events


async def sse_post(client: httpx.AsyncClient, url: str, body: dict[str, Any]) -> list[SSE]:
    r = await client.post(url, json=body)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    return parse_sse(r.text)
