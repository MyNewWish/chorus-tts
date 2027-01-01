"""Engine manager behind /ui and /admin: install engine environments, download weights
(license-gated), verify engines, and track long-running jobs.

Engine environments installed here live on the data volume (/data/envs, /data/src), built by the
same recipes the Dockerfile uses (scripts/engines/<env>.sh). Environments baked into the image
(/opt/envs) are read-only from here.
"""
from __future__ import annotations

import asyncio
import collections
import io
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .config import settings

log = logging.getLogger("chorus-tts.manager")

SCRIPTS_DIR = Path(os.getenv("ENGINE_SCRIPTS_DIR", "/srv/scripts/engines"))
RUNTIME_ENVS = settings.data_dir / "envs"
RUNTIME_SRC = settings.data_dir / "src"
RUNTIME_PYTHON = settings.data_dir / "python"
BAKED_ENVS = Path(settings.envs_dir)
BAKED_SRC = Path(os.getenv("BAKED_SRC_DIR", "/opt/src"))
HF_HUB = Path(os.getenv("HF_HOME", str(settings.data_dir / "hf"))) / "hub"
HF_TOKEN_FILE = settings.data_dir / "hf_token"  # saved in /ui
XET_CACHE = HF_HUB.parent / "xet"  # hf_xet stages chunks here before writing the files
MODELS_DIR = settings.data_dir / "models"
CONSENT_FILE = settings.data_dir / "consent.json"
VERIFY_FILE = settings.data_dir / "verify.json"
DISABLED_FILE = settings.data_dir / "disabled.json"  # engines switched off in /ui


# --------------------------------------------------------------------------- catalog
@dataclass(frozen=True)
class Weights:
    repo: str
    gb: float | None = None               # disk space, shown before the install; None: not known
    local_dir: str | None = None          # under /data/models; None -> HF cache
    allow_patterns: tuple[str, ...] | None = None

    def path(self) -> Path:
        if self.local_dir:
            return MODELS_DIR / self.local_dir
        return HF_HUB / ("models--" + self.repo.replace("/", "--"))

    def marker(self) -> Path:
        """Written when a download has finished."""
        return MODELS_DIR / ".complete" / (self.repo.replace("/", "--") + ".json")

    def unfinished(self) -> Path:
        """Exists from the start of a download until it succeeds. A refused or interrupted download can
        leave a few complete files (a gated repo still serves its LICENSE), so files alone prove nothing."""
        return self.marker().with_suffix(".unfinished")


@dataclass(frozen=True)
class License:
    name: str
    url: str
    consent: bool = False                 # must be accepted before download / use
    summary: str = ""


@dataclass(frozen=True)
class EngineEntry:
    name: str
    kind: str                             # builtin | worker
    title: str
    env: str | None = None                # worker env name (scripts/engines/<env>.sh)
    src: str | None = None                # source checkout dir name, if any
    licenses: tuple[License, ...] = ()
    weights: tuple[Weights, ...] = ()
    weights_note: str = ""
    gated: bool = False                   # weights need a Hugging Face login that accepted the terms
    extras: tuple[str, ...] = ()          # other downloads, relative to /data; deleted on uninstall
    notice: str = ""                      # shown in the UI, no consent needed
    sample: str = "Hello! This is a quick voice check from chorus TTS."


def _qwen_weights() -> tuple[Weights, ...]:
    return tuple(Weights(r, QWEN_TTS_GB.get(r)) for r in settings.qwen_model_ids().values())


QWEN_TTS_GB = {"Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice": 4.5, "Qwen/Qwen3-TTS-12Hz-1.7B-Base": 4.5,
               "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": 4.5, "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice": 2.5,
               "Qwen/Qwen3-TTS-12Hz-0.6B-Base": 2.5}
# Measured disk space of each env with its source checkout.
ENV_GB = {"core": 7.2, "chatterbox": 6.2, "indextts": 8.7, "cosyvoice": 6.6, "f5": 7.9, "breezyvoice": 8.3,
          "piper": 0.2, "stableaudio": 6.5, "qwen3asr": 6.8, "whisper": 1.4, "onnxasr": 0.2}


STABILITY = License(
    "Stability AI Community License", "https://stability.ai/license", consent=True,
    summary="Free for research and non-commercial use, and for commercial use by people and organizations with "
            "less than USD 1 million in annual revenue. Above that you need an Enterprise license.")
ASR_SAMPLE = "Hello! This sentence checks that speech is turned into text."
QWEN_ALIGNER = Weights("Qwen/Qwen3-ForcedAligner-0.6B", 1.8)     # word times; both sizes of Qwen3-ASR use it
ONNX_ASR_FILES = ("config.json", "vocab.txt", "README.md", "LICENSE*")
CATALOG: dict[str, EngineEntry] = {e.name: e for e in [
    EngineEntry("qwen3", "worker", "Qwen3-TTS", env="core",
                licenses=(License("Apache-2.0", "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base"),),
                weights=_qwen_weights()),
    EngineEntry("kokoro", "worker", "Kokoro-82M", env="core",
                licenses=(License("Apache-2.0", "https://huggingface.co/hexgrad/Kokoro-82M"),),
                weights=(Weights("hexgrad/Kokoro-82M", 0.4),)),
    EngineEntry("edge", "builtin", "Edge TTS",
                licenses=(License("Microsoft online service terms", "https://github.com/rany2/edge-tts"),),
                notice="Online service: the text you synthesize is sent to Microsoft. No local weights."),
    EngineEntry("chatterbox", "worker", "Chatterbox (multilingual)", env="chatterbox",
                licenses=(License("MIT", "https://huggingface.co/ResembleAI/chatterbox"),),
                weights=(Weights("ResembleAI/chatterbox", 3.2, allow_patterns=(
                    "ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json",
                    "conds.pt", "Cangjie5_TC.json")),),
                notice="Every output carries an imperceptible Perth watermark (Resemble AI)."),
    EngineEntry("indextts2", "worker", "IndexTTS-2", env="indextts", src="index-tts",
                licenses=(
                    License("bilibili Model Use License Agreement",
                            "https://github.com/index-tts/index-tts/blob/main/LICENSE", consent=True,
                            summary="Using the model means accepting bilibili's agreement. Royalty-free, but "
                                    "services with >100M monthly active users need a separate license."),
                    License("CC-BY-NC-4.0 (Amphion MaskGCT semantic codec)", "https://huggingface.co/amphion/MaskGCT",
                            consent=True, summary="IndexTTS-2 loads the MaskGCT codec, which is non-commercial."),
                ),
                weights=(Weights("IndexTeam/IndexTTS-2", 11.4, local_dir="IndexTTS-2"),),
                weights_note="Auxiliary models (MaskGCT codec, w2v-BERT 2.0, CAMPPlus, BigVGAN) download on "
                             "first use."),
    EngineEntry("cosyvoice3", "worker", "Fun-CosyVoice3 0.5B", env="cosyvoice", src="CosyVoice",
                licenses=(License("Apache-2.0", "https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512"),),
                weights=(Weights("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", 9.8, local_dir="Fun-CosyVoice3-0.5B-2512"),)),
    EngineEntry("f5", "worker", "F5-TTS v1", env="f5",
                licenses=(License("CC-BY-NC-4.0 (weights)", "https://huggingface.co/SWivid/F5-TTS", consent=True,
                                  summary="Pretrained weights are non-commercial (trained on the Emilia dataset)."),),
                weights=(Weights("SWivid/F5-TTS", 1.4, allow_patterns=("F5TTS_v1_Base/*",)),
                         Weights("charactr/vocos-mel-24khz", 0.1)),
                weights_note="Without a reference transcript, F5 also downloads a Whisper model for ASR.",
                extras=("hf/hub/models--openai--whisper-large-v3-turbo",)),
    EngineEntry("breezyvoice", "worker", "BreezyVoice (MediaTek Breeze TTS)", env="breezyvoice", src="BreezyVoice",
                licenses=(License("Apache-2.0", "https://huggingface.co/MediaTek-Research/BreezyVoice"),),
                weights=(Weights("MediaTek-Research/BreezyVoice-300M", 3.2),),
                weights_note="The G2PW polyphone model and whisper-base (ASR fallback) download on first use.",
                extras=("hf/hub/models--openai--whisper-base",),
                sample="今天天氣真好，我們一起去台北一零一看看吧。"),
    EngineEntry("piper", "worker", "Piper", env="piper",
                licenses=(License("GPL-3.0 (engine)", "https://github.com/OHF-Voice/piper1-gpl", consent=True,
                                  summary="The Piper engine is GPL-3.0. Each voice has its own dataset license "
                                          "(see its model card in rhasspy/piper-voices)."),),
                weights_note="Voices download on demand (the default voice on first use).", extras=("piper",)),
    EngineEntry("stable-audio-3-sfx", "worker", "Stable Audio 3 Small-SFX", env="stableaudio", gated=True,
                licenses=(STABILITY, License(
                    "Gemma Terms of Use (text encoder)", "https://ai.google.dev/gemma/terms", consent=True,
                    summary="The model reads prompts with Google's T5Gemma, which has its own terms and "
                            "prohibited uses.")),
                weights=(Weights("stabilityai/stable-audio-3-small-sfx", 3.5, allow_patterns=(
                    "model_config.json", "model.safetensors", "t5gemma-b-b-ul2/*", "LICENSE*", "NOTICE")),),
                sample="Heavy rain on a tin roof with distant thunder"),
    EngineEntry("stable-audio-open", "worker", "Stable Audio Open 1.0", env="stableaudio", gated=True,
                licenses=(STABILITY,),
                weights=(Weights("stabilityai/stable-audio-open-1.0", 5.3, allow_patterns=(
                    "model_index.json", "projection_model/*", "scheduler/*", "text_encoder/*", "tokenizer/*",
                    "transformer/*", "vae/*", "LICENSE*")),),
                sample="A wooden door creaks open slowly, then slams shut"),
    EngineEntry("qwen3-asr", "worker", "Qwen3-ASR 1.7B", env="qwen3asr",
                licenses=(License("Apache-2.0", "https://huggingface.co/Qwen/Qwen3-ASR-1.7B"),),
                weights=(Weights("Qwen/Qwen3-ASR-1.7B", 4.7), QWEN_ALIGNER), sample=ASR_SAMPLE),
    EngineEntry("qwen3-asr-0.6b", "worker", "Qwen3-ASR 0.6B", env="qwen3asr",
                licenses=(License("Apache-2.0", "https://huggingface.co/Qwen/Qwen3-ASR-0.6B"),),
                weights=(Weights("Qwen/Qwen3-ASR-0.6B", 1.9), QWEN_ALIGNER), sample=ASR_SAMPLE),
    EngineEntry("whisper-turbo", "worker", "Whisper turbo", env="whisper",
                licenses=(License("MIT", "https://huggingface.co/openai/whisper-large-v3-turbo"),),
                weights=(Weights("deepdml/faster-whisper-large-v3-turbo-ct2", 1.6),), sample=ASR_SAMPLE),
    EngineEntry("whisper-large-v3", "worker", "Whisper large-v3", env="whisper",
                licenses=(License("MIT", "https://huggingface.co/openai/whisper-large-v3"),),
                weights=(Weights("Systran/faster-whisper-large-v3", 3.1),), sample=ASR_SAMPLE),
    EngineEntry("whisper-small", "worker", "Whisper small", env="whisper",
                licenses=(License("MIT", "https://huggingface.co/openai/whisper-small"),),
                weights=(Weights("Systran/faster-whisper-small", 0.5),), sample=ASR_SAMPLE),
    EngineEntry("parakeet", "worker", "Parakeet TDT 0.6B v3", env="onnxasr",
                licenses=(License("CC-BY-4.0", "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3"),),
                weights=(Weights("istupakov/parakeet-tdt-0.6b-v3-onnx", 0.7, allow_patterns=(
                    *ONNX_ASR_FILES, "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx")),),
                notice="Model by NVIDIA, converted to ONNX by istupakov.", sample=ASR_SAMPLE),
    EngineEntry("cohere-nano", "worker", "Cohere Transcribe 2 Nano", env="onnxasr",
                licenses=(License("Apache-2.0", "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano"),),
                weights=(Weights("istupakov/cohere-transcribe-2.0-nano-onnx", 0.5, allow_patterns=(
                    *ONNX_ASR_FILES, "encoder-model.int8.onnx", "decoder-model.int8.onnx", "alignment.json")),),
                sample=ASR_SAMPLE),
    EngineEntry("sensevoice", "worker", "SenseVoice Small", env="onnxasr",
                licenses=(License("FunASR Model License 1.1",
                                  "https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE", consent=True,
                                  summary="Free to use, change and share when you name the source and the authors and "
                                          "keep the model name."),),
                weights=(Weights("istupakov/sensevoice-small-onnx", 0.25, allow_patterns=(*ONNX_ASR_FILES, "model.int8.onnx")),),
                notice="Model by FunAudioLLM (Alibaba Group), converted to ONNX by istupakov.", sample=ASR_SAMPLE),
]}


# --------------------------------------------------------------------------- consent
def _load_consent() -> dict:
    try:
        return json.loads(CONSENT_FILE.read_text("utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def consent_required(name: str) -> bool:
    return any(lic.consent for lic in CATALOG[name].licenses)


def consent_given(name: str) -> bool:
    if not consent_required(name):
        return True
    if name in settings.accept_licenses or "all" in settings.accept_licenses:
        return True
    return name in _load_consent()


def give_consent(name: str) -> dict:
    data = _load_consent()
    data[name] = {"accepted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "licenses": [lic.name for lic in CATALOG[name].licenses if lic.consent]}
    CONSENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONSENT_FILE.write_text(json.dumps(data, indent=2), "utf-8")
    return data[name]


def revoke_consent(name: str) -> None:
    data = _load_consent()
    if data.pop(name, None) is not None:
        CONSENT_FILE.write_text(json.dumps(data, indent=2), "utf-8")


# --------------------------------------------------------------------------- Hugging Face login
_ENV_HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()  # from .env / docker run, before any override


def apply_hf_token() -> str | None:
    """Put the active token into this process's environment, where huggingface_hub and the workers we
    start read it. A token saved in /ui overrides the container's HF_TOKEN; removing it falls back.
    Returns the source ("ui", "environment" or None), never the token."""
    saved = HF_TOKEN_FILE.read_text("utf-8").strip() if HF_TOKEN_FILE.is_file() else ""
    token = saved or _ENV_HF_TOKEN
    if token:
        os.environ["HF_TOKEN"] = token
    else:
        os.environ.pop("HF_TOKEN", None)
    return "ui" if saved else "environment" if token else None


def save_hf_token(token: str) -> str:
    """Check the token with Hugging Face, store it, and return the account name."""
    from huggingface_hub import HfApi

    account = HfApi().whoami(token=token)["name"]
    HF_TOKEN_FILE.unlink(missing_ok=True)
    fd = os.open(HF_TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    apply_hf_token()
    return account


def remove_hf_token() -> str | None:
    HF_TOKEN_FILE.unlink(missing_ok=True)
    return apply_hf_token()


# --------------------------------------------------------------------------- env / src paths
def env_dir(env: str) -> Path | None:
    """Installed env for a worker: runtime install first, then baked into the image."""
    for base in (RUNTIME_ENVS, BAKED_ENVS):
        d = base / env
        if (d / "bin" / "python").exists() and ((d / ".chorus-installed").exists() or base == BAKED_ENVS):
            return d
    return None


def is_installed(name: str) -> bool:
    """Whether an engine's program is there. Engines that share an env also need their own weights to
    count, or installing one would make the other look installed. Weights that engines share do not count."""
    e = CATALOG[name]
    if e.kind != "worker":
        return True
    if env_dir(e.env) is None:  # type: ignore[arg-type]
        return False
    return not _sharing(e) or any(weights_ready(w) for w in e.weights if not _weights_users(w, e))


def _sharing(e: EngineEntry) -> list[str]:
    """Other engines that run in the same env."""
    return [x.name for x in CATALOG.values() if x.env == e.env and x.name != e.name]


def _weights_users(w: Weights, e: EngineEntry) -> list[str]:
    """Other engines that load the same weights."""
    return [x.name for x in CATALOG.values() if w in x.weights and x.name != e.name]


def weights_ready(w: Weights) -> bool:
    p = w.path()
    return p.is_dir() and not w.unfinished().exists() and (w.marker().exists() or _cache_complete(p))


def src_dir(src: str) -> Path:
    for base in (RUNTIME_SRC, BAKED_SRC):
        if (base / src).exists():
            return base / src
    return RUNTIME_SRC / src


def _du(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _cache_complete(path: Path) -> bool:
    """Downloaded outside the manager (first use, older versions): complete when no partial files remain."""
    if any(path.rglob("*.incomplete")):
        return False
    if (path / "snapshots").is_dir():  # HF cache layout
        return any(f.is_file() or f.is_symlink() for f in (path / "snapshots").rglob("*"))
    return any(f.is_file() for f in path.rglob("*") if ".cache" not in f.parts)


def _has_xet() -> bool:
    try:
        import hf_xet  # noqa: F401
        return True
    except ImportError:
        return False


# --------------------------------------------------------------------------- jobs
@dataclass
class Job:
    id: str
    engine: str
    action: str
    status: str = "running"               # running | succeeded | failed | cancelled
    task: asyncio.Task | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    log: collections.deque = field(default_factory=lambda: collections.deque(maxlen=3000))
    result: dict | None = None
    error: str | None = None

    def write(self, line: str) -> None:
        self.log.append(line.rstrip("\n"))

    def as_dict(self, tail: int | None = 200) -> dict:
        lines = list(self.log)
        return {"id": self.id, "engine": self.engine, "action": self.action, "status": self.status,
                "started": self.started, "finished": self.finished, "result": self.result, "error": self.error,
                "log": lines[-tail:] if tail else lines}


def _espeak(text: str) -> bytes:
    """A spoken wav of `text`, robotic but clear."""
    return subprocess.run(["espeak-ng", "--stdout", text], capture_output=True, check=True).stdout


async def _stop(name: str) -> None:
    from .engines.worker import manager as workers

    if (w := workers.workers.get(name)) is not None and w.running:
        await workers.stop(w)


async def _kill(proc: asyncio.subprocess.Process) -> None:
    """Kill a process started with start_new_session=True, and everything it started."""
    if proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()


def _drop_partial_files(path: Path) -> None:
    """huggingface_hub does not resume these; without this they would stay on disk forever."""
    for f in list(path.rglob("*.incomplete")):  # list first: deleting while listing skips files
        f.unlink(missing_ok=True)


class EngineManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.active: dict[str, Job] = {}      # engine -> running job
        self._repo_locks = collections.defaultdict(asyncio.Lock)
        self._env_locks = collections.defaultdict(asyncio.Lock)  # engines sharing an env take turns
        try:  # last Verify result per engine, kept across restarts
            self.verify_results: dict[str, dict] = json.loads(VERIFY_FILE.read_text("utf-8"))
        except Exception:  # noqa: BLE001
            self.verify_results = {}
        try:
            self.disabled: set[str] = set(json.loads(DISABLED_FILE.read_text("utf-8")))
        except Exception:  # noqa: BLE001
            self.disabled = set()

    def set_enabled(self, name: str, enabled: bool) -> None:
        """Show or hide an engine in the REST API and MCP. `ENGINES` stays the outer limit."""
        disabled = self.disabled - {name} if enabled else self.disabled | {name}
        DISABLED_FILE.write_text(json.dumps(sorted(disabled)), "utf-8")
        self.disabled = disabled

    def _set_verify(self, name: str, res: dict | None) -> None:
        if res is None:
            if self.verify_results.pop(name, None) is None:
                return
        else:
            self.verify_results[name] = res
        try:
            VERIFY_FILE.write_text(json.dumps(self.verify_results, indent=2), "utf-8")
        except OSError:
            log.warning("could not save %s", VERIFY_FILE)

    # ---------------------------------------------------------------- status
    def weights_status(self, entry: EngineEntry) -> dict:
        items = []
        for w in entry.weights:
            p = w.path()
            size = _du(p)
            if size > 0 and weights_ready(w):
                state = "complete"
            else:
                state = "present" if size > 0 else "missing"
            items.append({"repo": w.repo, "state": state, "bytes": size, "path": str(p),
                          "shared": self._in_use_elsewhere(w, entry)})
        if not items:
            state = "none"
        elif all(i["state"] == "complete" for i in items):
            state = "complete"
        elif all(i["state"] == "missing" for i in items):
            state = "missing"
        else:
            state = "partial"
        return {"state": state, "bytes": sum(i["bytes"] for i in items if not i["shared"]), "repos": items, "note": entry.weights_note}

    @staticmethod
    def install_size(e: EngineEntry) -> dict | None:
        """Disk space that Install would still take, in GB, without what is already there."""
        if e.kind != "worker":
            return None
        missing = [w.gb for w in e.weights if not weights_ready(w)]
        return {"program_gb": 0 if env_dir(e.env) else ENV_GB.get(e.env),  # type: ignore[arg-type]
                "model_gb": None if None in missing else round(sum(missing), 2)}

    def _in_use_elsewhere(self, w: Weights, e: EngineEntry) -> bool:
        """Being installed counts too, as for the env. Being uninstalled does not, or both would keep them."""
        action = {n: self.active[n].action if n in self.active else None for n in _weights_users(w, e)}
        return any(a == "install" or a != "uninstall" and is_installed(n) for n, a in action.items())

    @staticmethod
    def _removable(e: EngineEntry, d: Path | None) -> bool:
        """Uninstall deletes the env only from the volume, and only when no other engine uses it."""
        return d is not None and d.parent == RUNTIME_ENVS and is_installed(e.name) \
            and not any(is_installed(n) for n in _sharing(e))

    def status(self, name: str, engine=None) -> dict:
        e = CATALOG[name]
        env = None
        if e.kind == "worker":
            d = env_dir(e.env)  # type: ignore[arg-type]
            env = {"installed": is_installed(name), "path": str(d) if d else None,
                   "source": None if d is None else ("image" if d.parent == BAKED_ENVS else "volume"),
                   "bytes": _du(d) if d else 0, "info": None, "removable": self._removable(e, d),
                   "shared_with": [CATALOG[n].title for n in _sharing(e)]}
            if d and (d / ".chorus-installed").exists():
                env["info"] = json.loads((d / ".chorus-installed").read_text("utf-8"))
        job = self.active.get(name)
        return {
            "name": name, "title": e.title, "kind": e.kind,
            "type": getattr(engine, "kind", "speech"), "on_gpu": getattr(engine, "on_gpu", False),
            "allowed": engine is not None,    # listed in ENGINES
            "enabled": engine is not None and name not in self.disabled,
            "description": getattr(engine, "description", ""),
            "languages": list(getattr(engine, "languages", [])),
            "voice_clone": getattr(engine, "supports_clone", False),
            "loaded": bool(getattr(engine, "running", getattr(engine, "_loaded", engine is not None))),
            "env": env,
            "weights": self.weights_status(e), "install_size": self.install_size(e),
            "licenses": [lic.__dict__ for lic in e.licenses],
            "consent_required": consent_required(name), "consent_given": consent_given(name),
            "notice": e.notice, "gated": e.gated,
            "model_pages": [f"https://huggingface.co/{w.repo}" for w in e.weights] if e.gated else [],
            "job": job.as_dict(tail=0) if job else None,
            "last_verify": self._last_verify(name),
        }

    def _last_verify(self, name: str) -> dict | None:
        res = self.verify_results.get(name)
        if res and not (settings.outputs_dir / res["url"].rsplit("/", 1)[-1]).is_file():
            return {**res, "url": None}     # the clip was cleared or has expired
        return res

    # ---------------------------------------------------------------- jobs
    def clear_jobs(self) -> int:
        """Forget all finished jobs and their logs; returns how many."""
        done = [j.id for j in self.jobs.values() if j.status != "running"]
        for i in done:
            del self.jobs[i]
        return len(done)

    def start(self, name: str, action: str, coro_fn) -> Job:
        if name in self.active:
            raise RuntimeError(f"{name} is busy ({self.active[name].action}); wait for job {self.active[name].id}")
        job = Job(id=uuid.uuid4().hex[:12], engine=name, action=action)
        self.jobs[job.id] = job
        self.active[name] = job

        async def runner():
            try:
                job.result = await coro_fn(job)
                job.status = "succeeded"
                job.write(f"✔ {action} finished")
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.write(f"{action} cancelled")
            except Exception as e:  # noqa: BLE001
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
                job.write(f"✘ {action} failed: {job.error}")
                log.exception("job %s %s %s failed", job.id, name, action)
            finally:
                job.finished = time.time()
                self.active.pop(name, None)
                while len(self.jobs) > 200:  # forget old finished jobs
                    oldest = next(iter(self.jobs))
                    if self.jobs[oldest].status == "running":
                        break
                    self.jobs.pop(oldest)

        job.task = asyncio.create_task(runner())
        return job

    async def cancel(self, job: Job) -> None:
        """Stop a running job. Finished files of a download are kept, so installing again continues."""
        if job.status != "running" or job.task is None:
            raise ValueError("this job is not running")
        if job.action == "uninstall":
            raise ValueError("an uninstall cannot be cancelled")
        job.task.cancel()
        await asyncio.wait({job.task}, timeout=30)

    # ---------------------------------------------------------------- actions
    async def install(self, job: Job, engine) -> dict:
        e = CATALOG[job.engine]
        if e.kind != "worker":
            raise ValueError(f"{e.name} is built into the image; nothing to install")
        script = SCRIPTS_DIR / f"{e.env}.sh"
        for name in (e.name, *_sharing(e)):
            await _stop(name)
        env = {**{k: v for k, v in os.environ.items() if k != "HF_TOKEN"},  # the recipes run third-party code
               "ENVS_DIR": str(RUNTIME_ENVS), "SRC_DIR": str(RUNTIME_SRC),
               "UV_PYTHON_INSTALL_DIR": str(RUNTIME_PYTHON), "UV_NO_CACHE": "1",
               "UV_PYTHON_PREFERENCE": "only-managed", "VIRTUAL_ENV": ""}
        job.write(f"$ bash {script}")
        proc = await asyncio.create_subprocess_exec(
            "bash", str(script), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env,
            start_new_session=True)
        assert proc.stdout is not None
        rc = None
        try:
            async for raw in proc.stdout:
                job.write(raw.decode(errors="replace"))
            rc = await proc.wait()
        finally:
            if rc != 0:
                await _kill(proc)
                await asyncio.to_thread(shutil.rmtree, RUNTIME_ENVS / e.env, True)  # type: ignore[operator]
        if rc != 0:
            raise RuntimeError(f"install script exited with code {rc}")
        if engine is not None:
            engine.reset_cache()
        return {"env": str(RUNTIME_ENVS / e.env)}  # type: ignore[operator]

    async def download(self, job: Job) -> dict:
        e = CATALOG[job.engine]
        if not consent_given(e.name):
            raise PermissionError("license consent required before downloading weights")
        if not e.weights:
            job.write("nothing to pre-download: " + (e.weights_note or e.notice or "no local weights"))
            return {}
        workers = settings.hf_download_workers

        async def fetch(w: Weights) -> None:
            async with self._repo_locks[w.repo]:        # engines that share weights can be installed together
                await fetch_repo(w)

        async def fetch_repo(w: Weights) -> None:
            # Files within a repo download max_workers at a time; with hf_xet installed, large
            # files are also fetched as parallel chunks. All repos of an engine run concurrently.
            target = w.path()
            w.unfinished().parent.mkdir(parents=True, exist_ok=True)
            w.unfinished().touch()
            await asyncio.to_thread(_drop_partial_files, target)
            job.write(f"downloading {w.repo}" + (f" ({', '.join(w.allow_patterns)})" if w.allow_patterns else "")
                      + f" -> {target}")
            kwargs = {"repo_id": w.repo, "max_workers": workers}
            if w.allow_patterns:
                kwargs["allow_patterns"] = list(w.allow_patterns)
            if w.local_dir:
                kwargs["local_dir"] = str(target)
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "app.fetch", json.dumps(kwargs), cwd=Path(__file__).parents[1],
                env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}, stderr=asyncio.subprocess.PIPE,
                start_new_session=True)
            fut = asyncio.ensure_future(proc.communicate())
            # Progress counts the xet chunk cache too (shared by concurrent repos, so the rate is
            # approximate when an engine has several repos).
            def seen() -> int:
                return _du(target) + _du(XET_CACHE)

            start = last = seen()
            t_last = time.time()
            try:
                while not fut.done():
                    await asyncio.wait({fut}, timeout=5)
                    now_b, now_t = seen(), time.time()
                    rate = (now_b - last) / max(now_t - t_last, 1e-6)
                    last, t_last = now_b, now_t
                    if not fut.done():
                        job.write(f"  {w.repo}: {(now_b - start) / 1e9:.2f} GB fetched, {rate / 1e6:.0f} MB/s")
            finally:
                if not fut.done():  # cancelled
                    await _kill(proc)
                    await fut
                if proc.returncode != 0:
                    await asyncio.to_thread(_drop_partial_files, target)
            if proc.returncode == 3:
                raise PermissionError(
                    f"Hugging Face refused access to {w.repo}. Accept its terms at https://huggingface.co/{w.repo} "
                    "and check that your token belongs to the same account and can read gated models")
            if proc.returncode != 0:
                reason = fut.result()[1].decode(errors="replace").strip().splitlines() or ["unknown error"]
                raise RuntimeError(f"could not download {w.repo}: {reason[-1]}")
            w.marker().write_text(json.dumps({"repo": w.repo, "at": time.time()}), "utf-8")
            w.unfinished().unlink(missing_ok=True)
            job.write(f"  {w.repo}: done, {_du(target) / 1e9:.2f} GB")

        t0 = time.time()
        try:  # unlike gather, a TaskGroup stops the other downloads and waits for their cleanup
            async with asyncio.TaskGroup() as group:
                for w in e.weights:
                    group.create_task(fetch(w))
        except* Exception as errors:
            raise errors.exceptions[0] from None
        job.write(f"all weights downloaded in {time.time() - t0:.0f}s "
                  f"(hf_xet {'on' if _has_xet() else 'off'}, {workers} parallel files per repo)")
        if e.weights_note:
            job.write("note: " + e.weights_note)
        return {"bytes": self.weights_status(e)["bytes"]}

    async def setup(self, job: Job, engine) -> dict:
        """Everything an engine needs: its environment (if missing) and its weights. Also repairs."""
        e = CATALOG[job.engine]
        if not consent_given(e.name):
            raise PermissionError("license consent required before installing")
        async with self._env_locks[e.env]:
            if env_dir(e.env) is None:  # type: ignore[arg-type]
                await self.install(job, engine)
            else:
                job.write("program already installed; checking the model files")
        res = await self.download(job)
        if engine is not None:
            engine.reset_cache()
        return res

    async def uninstall(self, job: Job, engine) -> dict:
        """Remove the environment, source checkout, weights and other downloads of an add-on."""
        e = CATALOG[job.engine]
        freed = (await self.remove_weights(e.name, engine))["freed_bytes"]
        for rel in e.extras:
            freed += await asyncio.to_thread(_du, settings.data_dir / rel)
            await asyncio.to_thread(shutil.rmtree, settings.data_dir / rel, True)
        async with self._env_locks[e.env]:
            d = env_dir(e.env)  # type: ignore[arg-type]
            # Being installed counts too: that job checked the env and is now downloading weights.
            users = [n for n in _sharing(e) if is_installed(n) or n in self.active and self.active[n].action == "install"]
            if d is None:
                pass
            elif d.parent != RUNTIME_ENVS:
                job.write("the program is part of the image, so only the model files were removed")
            elif users:
                job.write(f"kept the program: {', '.join(CATALOG[n].title for n in users)} uses it too")
            else:
                freed += await asyncio.to_thread(_du, d)
                await self.remove_env(e.name, engine)
        if e.name in self.disabled:  # a later install starts enabled
            self.set_enabled(e.name, True)
        job.write(f"freed {freed / 1e9:.1f} GB")
        return {"freed_bytes": freed}

    async def verify(self, job: Job, service) -> dict:
        e = CATALOG[job.engine]
        if not consent_given(e.name):
            raise PermissionError("license consent required before running this engine")
        public = __import__("app.service", fromlist=["PUBLIC_MODEL_NAMES"]).PUBLIC_MODEL_NAMES[e.name]
        job.write(f"loading {e.name} (the first load can download auxiliary models and take minutes)")
        t0 = time.time()
        try:
            return await self._verify(job, service, e, public, t0)
        except asyncio.CancelledError:
            from .engines.worker import manager as workers

            if e.name in workers.workers:
                workers.abandon(workers.workers[e.name])
            raise

    async def _verify(self, job: Job, service, e: EngineEntry, public: str, t0: float) -> dict:
        from .history import source
        from .schemas import SoundRequest, SpeechRequest
        from .service import SpeechOutput

        source.set("test")      # this job's own task: nothing else is affected

        await service.engines[e.name].load()
        load_s = time.time() - t0
        kind = service.engines[e.name].kind
        # An ASR engine needs a recording. espeak-ng is in the image, so no other engine has to be installed.
        clip = await asyncio.to_thread(_espeak, e.sample) if kind == "asr" else b""
        job.write(f"loaded in {load_s:.1f}s; {'transcribing' if clip else 'generating'}: {e.sample!r}")
        t1 = time.time()
        transcript = None
        if kind == "asr":
            heard = await service.transcribe(io.BytesIO(clip), public)
            if not heard.text:
                raise RuntimeError("the engine heard nothing in the sample recording")
            transcript = heard.text
            job.write(f"heard: {transcript!r}")
            out = SpeechOutput(data=clip, media_type="audio/wav", fmt="wav", engine=e.name, duration=heard.duration)
        elif kind == "sound":
            out = await service.sound(SoundRequest(model=public, prompt=e.sample))
        else:
            out = await service.speak(SpeechRequest(model=public, input=e.sample))
        synth_s = time.time() - t1
        fid = service.save_output(out)
        res = {"ok": True, "at": time.time(), "load_seconds": round(load_s, 1),
               "synth_seconds": round(synth_s, 2), "audio_seconds": out.duration,
               "rtf": round(synth_s / out.duration, 2) if out.duration else None,
               "url": service.file_url(fid), "text": e.sample, "transcript": transcript}
        job.write(f"✔ {out.duration:.1f}s of audio in {synth_s:.1f}s (RTF {res['rtf']})")
        self._set_verify(e.name, res)
        return res

    async def remove_env(self, name: str, engine) -> dict:
        e = CATALOG[name]
        if e.kind != "worker":
            raise ValueError("built-in engines have no removable environment")
        d = env_dir(e.env)  # type: ignore[arg-type]
        if d is None:
            return {"removed": False}
        if d.parent != RUNTIME_ENVS:
            raise ValueError("this environment is baked into the image; it cannot be removed at runtime")
        for n in (name, *_sharing(e)):
            await _stop(n)
        await asyncio.to_thread(shutil.rmtree, d, True)
        if e.src:
            await asyncio.to_thread(shutil.rmtree, RUNTIME_SRC / e.src, True)
        if engine is not None:
            engine.reset_cache()
        self._set_verify(name, None)
        return {"removed": True}

    async def remove_weights(self, name: str, engine) -> dict:
        e = CATALOG[name]
        await _stop(name)
        if engine is not None and hasattr(engine, "reset_cache"):
            engine.reset_cache()
        freed = 0
        for w in e.weights:
            if self._in_use_elsewhere(w, e):
                continue
            p = w.path()
            freed += _du(p)
            await asyncio.to_thread(shutil.rmtree, p, True)
            w.marker().unlink(missing_ok=True)
            w.unfinished().unlink(missing_ok=True)
        self._set_verify(name, None)
        return {"freed_bytes": freed}


manager = EngineManager()
