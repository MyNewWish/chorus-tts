"""Tiny stdlib HTTP server shared by all isolated engine workers.

Each worker runs in its own Python environment (its own torch/transformers pins)
and only needs numpy. The main app talks to it over 127.0.0.1:

  GET  /health      -> {"ok": true}
  GET  /voices      -> {"voices": [{"id", "name", "language", "gender", "description"}]}
  POST /synthesize  -> body {"items": [Item...]}
                       resp {"results": [{"ok", "sr", "channels", "audio" (b64 float32 LE, interleaved)}
                                         | {"ok": true, "text", "language"}   (ASR engines)
                                         | {"ok": false, "error"}], "gpu_bytes": size of the model on the GPU}
  POST /park        -> move the model from the GPU to system memory; resp {"gpu_bytes": still held}
  POST /unpark      -> move it back

Item keys: text, voice, language, instructions, speed, ref_audio (wav path), ref_text, voice_design,
options (dict). Audio is mono unless the engine sets `stereo`.
ASR engines get only audio (path of a 16 kHz mono wav), start and stop (the samples to transcribe), language
and timestamps, and their synth returns a dict. With timestamps it also has words: [[text, start, end], ...] in
seconds from `start`. Joined, the texts are the transcript, so they carry its spaces and punctuation; they may be
parts of words. Engines with `two_passes` return words only for a second request, with the transcript in align and the language of most of
the recording in main_language.
Requests are handled one at a time (single thread) so GPU work never overlaps.
"""
from __future__ import annotations

import argparse
import base64
import gc
import json
import logging
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

log = logging.getLogger("worker")


class WorkerEngine:
    """Subclass and implement load() + synth(); override synth_batch for native batching."""

    name = "worker"
    stereo = False      # True: synth returns (channels, samples) and channels are kept
    _parked: list | None = None

    def load(self) -> None:
        raise NotImplementedError

    def synth(self, item: dict) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def synth_batch(self, items: list[dict]) -> list[tuple[np.ndarray, int] | Exception]:
        out: list[tuple[np.ndarray, int] | Exception] = []
        for it in items:
            try:
                out.append(self.synth(it))
            except Exception as e:  # noqa: BLE001
                log.error("synth failed: %s\n%s", e, traceback.format_exc())
                out.append(e)
        return out

    def voices(self) -> list[dict]:
        return []

    def onnx_sessions(self) -> list[tuple[object, str]]:
        """(owner, attribute) of every onnxruntime session on the GPU. They cannot move, so parking
        closes them and coming back opens them again."""
        return []

    def park(self) -> None:
        """Move every torch module and tensor reachable from this engine to system memory."""
        if self._parked is None:
            self._onnx = []
            for owner, attr in self.onnx_sessions():
                s = getattr(owner, attr)
                self._onnx.append((owner, attr, type(s), s._model_path, s.get_session_options(), s.get_providers()))
                setattr(owner, attr, None)
                del s
            self._parked = move_off_gpu(self)

    def unpark(self) -> None:
        if self._parked is None:
            return
        move_to_gpu(self._parked)
        for owner, attr, cls, path, options, providers in self._onnx:
            setattr(owner, attr, cls(path, sess_options=options, providers=providers))
        self._parked = None


def move_off_gpu(root) -> list[tuple]:
    """Move everything reachable from `root` to system memory; returns what move_to_gpu needs."""
    if "torch" not in sys.modules:
        return []
    import torch

    owners = _cuda_owners(root)
    for owner, key in owners:
        _place(owner, key, "cpu")
    gc.collect()
    # cuBLAS keeps an 8 MB workspace inside PyTorch's cache. It pins the block it lies in, which can be
    # gigabytes after a long input; it is allocated again when needed.
    if torch.cuda.is_initialized() and hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    return owners


def move_to_gpu(owners: list[tuple]) -> None:
    for owner, key in owners:
        _place(owner, key, "cuda")


def _place(owner, key, device: str) -> None:
    if key is None:
        owner.to(device)                       # a module moves in place
    elif isinstance(owner, (dict, list)):
        owner[key] = owner[key].to(device)
    else:
        setattr(owner, key, getattr(owner, key).to(device))


def _cuda_owners(root) -> list[tuple]:
    """(module, None) for each module holding GPU weights, and (owner, key) for each loose GPU tensor. Engines keep both in plain attributes, dicts and lists, so walking those finds them."""
    import torch

    found: list[tuple] = []
    seen: set[int] = set()
    stack = [root]
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, dict):
            items = list(o.items())
        elif isinstance(o, (list, tuple, set)):
            items = list(enumerate(o)) if len(o) < 5000 else []
        elif hasattr(o, "__dict__") and not isinstance(o, type) and type(o).__module__ != "builtins":
            items = list(vars(o).items())
        else:
            continue
        if isinstance(o, torch.nn.Module) and any(
                t.is_cuda for t in (*o.parameters(recurse=False), *o.buffers(recurse=False))):
            found.append((o, None))
        for k, v in items:
            if isinstance(v, torch.nn.Parameter):
                continue
            if isinstance(v, torch.Tensor):
                if v.is_cuda and not isinstance(o, (tuple, set)):
                    found.append((o, k))
            else:
                stack.append(v)
    return found


def _gpu_bytes() -> int:
    """GPU memory held by live tensors: between requests, that is the size of the model."""
    if "torch" not in sys.modules:
        return 0
    import torch

    if not torch.cuda.is_initialized():
        return 0
    return torch.cuda.memory_allocated()


DATA_DIR = os.getenv("WORKER_DATA_DIR", "/data")

LANG_CODES = {
    "auto": None, "chinese": "zh", "mandarin": "zh", "english": "en", "japanese": "ja", "korean": "ko",
    "german": "de", "french": "fr", "russian": "ru", "portuguese": "pt", "spanish": "es", "italian": "it",
    "arabic": "ar", "hindi": "hi", "dutch": "nl", "polish": "pl", "turkish": "tr", "swedish": "sv",
}


def iso_lang(lang: str | None) -> str | None:
    """'English' / 'en-US' / 'zh_CN' -> 'en' / 'en' / 'zh'."""
    if not lang:
        return None
    key = lang.strip().lower()
    if key in LANG_CODES:
        return LANG_CODES[key]
    return key.replace("_", "-").split("-")[0] or None


# Names people use for speech-to-text languages; other languages are given by code.
ASR_LANG_NAMES = {**{k: v for k, v in LANG_CODES.items() if v}, "cantonese": "yue", "indonesian": "id", "thai": "th",
                  "vietnamese": "vi", "malay": "ms", "danish": "da", "finnish": "fi", "czech": "cs", "filipino": "fil",
                  "persian": "fa", "greek": "el", "romanian": "ro", "hungarian": "hu", "macedonian": "mk",
                  "ukrainian": "uk", "bulgarian": "bg", "croatian": "hr", "slovak": "sk", "slovenian": "sl",
                  "estonian": "et", "latvian": "lv", "lithuanian": "lt", "maltese": "mt", "hebrew": "he",
                  "norwegian": "no"}


def asr_language(lang: str | None, supported) -> str | None:
    """'en', 'en-US' or 'English' -> 'en'; None or 'auto' -> None (detect it)."""
    key = (lang or "auto").strip().lower().replace("_", "-")
    if key in ("", "auto"):
        return None
    code = ASR_LANG_NAMES.get(key) or key.split("-")[0]
    if code not in supported:
        raise ValueError(f"unsupported language '{lang}'. Use one of {list(supported)}, or leave it out to detect it")
    return code


def guess_lang(text: str) -> str:
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:
            return "ja"
        if 0xAC00 <= o <= 0xD7AF:
            return "ko"
        if 0x4E00 <= o <= 0x9FFF:
            return "zh"
    return "en"


def to_mono_f32(wav) -> np.ndarray:
    if hasattr(wav, "detach"):
        wav = wav.detach().float().cpu().numpy()
    wav = np.asarray(wav)
    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    wav = wav.astype(np.float32).squeeze()
    if wav.ndim > 1:  # (channels, n) or (n, channels)
        wav = wav.mean(axis=0 if wav.shape[0] < wav.shape[-1] else -1)
    return wav


def encode_result(o, stereo: bool) -> dict:
    if isinstance(o, dict):
        return {"ok": True, **o}
    # synth may return (wav, sr) or (wav, sr, speed_applied)
    wav, sr = o[0], o[1]
    channels = 1
    if stereo:
        if hasattr(wav, "detach"):
            wav = wav.detach().float().cpu().numpy()
        wav = np.atleast_2d(np.asarray(wav, dtype=np.float32))
        channels = wav.shape[0]
        wav = wav.T
    else:
        wav = to_mono_f32(wav)
    return {"ok": True, "sr": int(sr), "channels": channels, "speed_applied": bool(o[2]) if len(o) > 2 else False,
            "audio": base64.b64encode(np.ascontiguousarray(wav, dtype="<f4").tobytes()).decode()}


def serve(engine: WorkerEngine) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--list-voices", action="store_true", help="print voices as JSON (no model load)")
    args = ap.parse_args()
    if args.list_voices:
        print(json.dumps(engine.voices()))
        return
    if not args.port:
        ap.error("--port is required")
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), stream=sys.stdout,
                        format=f"%(asctime)s %(levelname)s [{engine.name}] %(message)s")
    log.info("loading %s ...", engine.name)
    engine.load()
    log.info("%s ready on %s:%d", engine.name, args.host, args.port)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # silence default access log
            pass

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True, "engine": engine.name})
            if self.path == "/voices":
                try:
                    return self._send(200, {"voices": engine.voices()})
                except Exception as e:  # noqa: BLE001
                    return self._send(500, {"error": str(e)})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path in ("/park", "/unpark"):
                try:
                    getattr(engine, self.path[1:])()
                    return self._send(200, {"gpu_bytes": _gpu_bytes()})
                except Exception as e:  # noqa: BLE001
                    log.error("%s failed: %s\n%s", self.path, e, traceback.format_exc())
                    return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            if self.path != "/synthesize":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                items = json.loads(self.rfile.read(n))["items"]
                outs = engine.synth_batch(items)
                results = []
                for o in outs:
                    if isinstance(o, Exception):
                        results.append({"ok": False, "error": f"{type(o).__name__}: {o}"})
                    else:
                        results.append(encode_result(o, engine.stereo))
                self._send(200, {"results": results, "gpu_bytes": _gpu_bytes()})
            except Exception as e:  # noqa: BLE001
                log.error("request failed: %s\n%s", e, traceback.format_exc())
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    HTTPServer((args.host, args.port), Handler).serve_forever()
