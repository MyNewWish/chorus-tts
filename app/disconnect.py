"""Stop long work when its client goes away: neither FastAPI nor the MCP library does that by itself."""
from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

from starlette.requests import ClientDisconnect, Request


async def _disconnected(request: Request) -> None:
    # Not request.is_disconnected(): it never notices anything behind an @app.middleware.
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def until_disconnect(request: Request, work: Coroutine) -> Any:
    """The result of `work`; if the client disconnects first, `work` is cancelled and ClientDisconnect raised.
    The body of the request must have been read."""
    task, gone = asyncio.create_task(work), asyncio.create_task(_disconnected(request))
    try:
        await asyncio.wait({task, gone}, return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            raise ClientDisconnect("the client disconnected")
        return task.result()
    finally:
        task.cancel()
        gone.cancel()
