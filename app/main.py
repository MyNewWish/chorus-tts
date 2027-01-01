"""FastAPI entrypoint: OpenAI-compatible REST API + MCP (Streamable HTTP) on one port."""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .admin import router as admin_router
from .admin import ui_router
from .api import TRANSCRIPTIONS, http_error, router
from .config import settings
from .mcp_server import build_http_app, mcp
from .history import history
from .service import FileTooLarge, check_asr_size, service

# force: importing the MCP server has already configured logging, without time or logger name.
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), force=True,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("chorus-tts")

mcp_app = build_http_app()  # serves /mcp


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    history.open()
    await service.startup()
    cleanup = asyncio.create_task(service.cleanup_loop())
    async with mcp.session_manager.run():
        log.info("chorus-tts ready: engines=%s default=%s", service.available(), service.default_engine())
        yield
    cleanup.cancel()
    await service.shutdown()
    history.close()


app = FastAPI(title="chorus-tts", version="1.0.0", lifespan=lifespan,
              description="Many TTS engines behind one OpenAI-compatible API and an MCP endpoint at /mcp: "
                          "Qwen3-TTS, Kokoro, Edge TTS, Chatterbox, IndexTTS-2, CosyVoice 3, F5-TTS, "
                          "BreezyVoice and Piper, with voice cloning and batching, plus Stable Audio sound effects and "
                          "speech to text and subtitles with Qwen3-ASR, Whisper, Parakeet and others")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-TTS-Engine", "X-Audio-Duration", "X-Seed", "Mcp-Session-Id"])

OPEN_PATHS = {"/", "/ui", "/health", "/docs", "/openapi.json", "/redoc"}  # /ui asks for the key itself


@app.middleware("http")
async def auth(request: Request, call_next):
    if settings.api_key and request.url.path not in OPEN_PATHS and request.method != "OPTIONS" \
            and not request.url.path.startswith("/files/"):
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        if not hmac.compare_digest(token.encode(), settings.api_key.encode()):
            return JSONResponse({"error": {"message": "invalid API key", "type": "auth_error"}}, status_code=401)
    if request.url.path == TRANSCRIPTIONS:      # refuse a huge file before receiving it
        try:
            check_asr_size(int(request.headers.get("content-length") or 0))
        except FileTooLarge as e:
            err = http_error(e)
            return JSONResponse({"detail": err.detail}, status_code=err.status_code)
    return await call_next(request)


app.include_router(router)
app.include_router(admin_router)
app.include_router(ui_router)
app.mount("/", mcp_app)  # must be last: FastAPI routes above take precedence


def run() -> None:
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    run()
