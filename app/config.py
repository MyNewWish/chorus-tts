"""Runtime configuration, read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _list(name: str, default: str) -> list[str]:
    return [x.strip().lower() for x in os.getenv(name, default).split(",") if x.strip()]


@dataclass
class Settings:
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    api_key: str | None = os.getenv("API_KEY") or None
    public_base_url: str = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")

    data_dir: Path = Path(os.getenv("DATA_DIR", "/data"))
    # Engines that may be used. Only edge is built in; the rest are installed from /ui.
    engines: list[str] = field(default_factory=lambda: _list(
        "ENGINES", "qwen3,kokoro,edge,chatterbox,indextts2,cosyvoice3,f5,piper,breezyvoice,"
                   "stable-audio-3-sfx,stable-audio-open,qwen3-asr,qwen3-asr-0.6b,whisper-turbo,"
                   "whisper-large-v3,whisper-small,parakeet,cohere-nano,sensevoice"))
    # Engine used for OpenAI model names like tts-1 / tts-1-hd / gpt-4o-mini-tts
    default_engine: str = os.getenv("DEFAULT_ENGINE", "qwen3").lower()
    # Engines loaded into system memory at startup and kept there; the rest load on first use.
    preload_engines: list[str] = field(default_factory=lambda: _list("PRELOAD_ENGINES", ""))
    # Engine manager (/ui, /admin): install engines, download weights, verify
    admin_enabled: bool = _bool("ADMIN_ENABLED", True)
    # Files fetched at once per Hugging Face repo (huggingface_hub default is 8)
    hf_download_workers: int = int(os.getenv("HF_DOWNLOAD_WORKERS", "8"))
    # Pre-accept licenses for headless deployments, e.g. "f5,indextts2,piper" or "all".
    accept_licenses: list[str] = field(default_factory=lambda: _list("ACCEPT_LICENSES", ""))

    # Isolated worker processes
    envs_dir: str = os.getenv("ENVS_DIR", "/opt/envs")
    workers_dir: str = os.getenv("WORKERS_DIR", "/srv/workers")
    worker_base_port: int = int(os.getenv("WORKER_BASE_PORT", "8100"))
    max_active_workers: int = int(os.getenv("MAX_ACTIVE_WORKERS", "1"))  # engines on the GPU at once
    # Seconds an engine stays on the GPU after its queue is empty, before it moves to system memory.
    # 0: at once (the GPU is shared with other programs); -1: until another engine needs the room.
    gpu_idle_seconds: int = int(os.getenv("GPU_IDLE_SECONDS", "0"))
    gpu_wait_seconds: int = int(os.getenv("GPU_WAIT_SECONDS", "60"))  # wait for other programs to free the GPU
    max_queue: int = int(os.getenv("MAX_QUEUE", "100"))               # requests waiting at once
    worker_idle_seconds: int = int(os.getenv("WORKER_IDLE_SECONDS", "900"))
    worker_start_timeout: int = int(os.getenv("WORKER_START_TIMEOUT", "1800"))  # first start downloads weights

    # Qwen3-TTS
    qwen_size: str = os.getenv("QWEN_MODEL_SIZE", "1.7B")  # 1.7B or 0.6B
    qwen_custom_model: str = os.getenv("QWEN_CUSTOM_MODEL", "")
    qwen_base_model: str = os.getenv("QWEN_BASE_MODEL", "")
    # VoiceDesign is only published at 1.7B; off by default to save VRAM
    qwen_design_model: str = os.getenv("QWEN_DESIGN_MODEL", "")
    qwen_enable_design: bool = _bool("QWEN_ENABLE_DESIGN", False)
    # QWEN_ATTN, QWEN_DTYPE and MAX_BATCH_SIZE are read by workers/qwen3_worker.py.
    qwen_default_speaker: str = os.getenv("QWEN_DEFAULT_SPEAKER", "Ryan")

    # Batching
    batch_wait_ms: int = int(os.getenv("BATCH_WAIT_MS", "30"))
    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", "300"))
    max_batch_items: int = int(os.getenv("MAX_BATCH_ITEMS", "64"))  # per HTTP batch request
    max_input_chars: int = int(os.getenv("MAX_INPUT_CHARS", "8000"))

    # Speech to text
    asr_max_minutes: float = float(os.getenv("ASR_MAX_MINUTES", "240"))      # longest recording
    asr_max_upload_mb: int = int(os.getenv("ASR_MAX_UPLOAD_MB", "2048"))     # largest file
    asr_cpu_threads: int = int(os.getenv("ASR_CPU_THREADS", "4"))            # what a speech-to-text engine uses

    # Kokoro
    kokoro_repo: str = os.getenv("KOKORO_REPO", "hexgrad/Kokoro-82M")
    kokoro_default_voice: str = os.getenv("KOKORO_DEFAULT_VOICE", "af_heart")

    # Edge
    edge_default_voice: str = os.getenv("EDGE_DEFAULT_VOICE", "en-US-AvaMultilingualNeural")
    edge_concurrency: int = int(os.getenv("EDGE_CONCURRENCY", "8"))

    # Output files served at /files (used by MCP to return links)
    output_ttl_seconds: int = int(os.getenv("OUTPUT_TTL_SECONDS", "86400"))

    history: bool = _bool("HISTORY", True)      # list what was created, with its text, in /ui

    def qwen_model_ids(self) -> dict[str, str]:
        size = self.qwen_size
        ids = {
            "custom": self.qwen_custom_model or f"Qwen/Qwen3-TTS-12Hz-{size}-CustomVoice",
            "base": self.qwen_base_model or f"Qwen/Qwen3-TTS-12Hz-{size}-Base",
        }
        if self.qwen_enable_design:
            ids["design"] = self.qwen_design_model or "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
        return ids

    @property
    def voices_dir(self) -> Path:
        return self.data_dir / "voices"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"


settings = Settings()
