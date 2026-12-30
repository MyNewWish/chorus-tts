# AGENTS.md

chorus-tts is a self-hosted TTS server for NVIDIA GPUs that ships as one Linux Docker image. It has an OpenAI-compatible REST API and an MCP server, served on port 8000. User-facing docs are in `README.md`; the human build, dev-loop and publish workflow is in `DEVELOPMENT.md`; this file covers what you need in order to change the code.

## Architecture

Requests flow **API/MCP → `TTSService` → Engine → audio encode**.

- `app/api.py` (REST) and `app/mcp_server.py` (MCP tools) are thin adapters. Both build a `SpeechRequest` and call `service` in `app/service.py`. Put new behaviour in the service so both surfaces get it.
- `TTSService` owns routing: it maps a `model` alias, then the voice-name shape, to an engine, and turns a saved voice or `reference_audio` into a clone request. It also runs batch requests, which must resolve to a single engine (`speak_batch` rejects a mix, since several workers would load at once), and encodes through ffmpeg.
- An **engine** implements `Engine` (`app/engines/base.py`). Engines come in two kinds:
  - **In-process**: `qwen3`, `kokoro` and `edge` run inside the main venv (`/opt/venv`, Python 3.12, torch 2.8 cu128).
  - **Worker** (add-on): `chatterbox`, `indextts2`, `cosyvoice3`, `f5`, `piper` and `breezyvoice` each run in their own venv, because they pin incompatible torch/transformers versions. The default image ships **none** of them; users install them at runtime from `/ui` into `/data/envs/<env>` (source checkouts in `/data/src`). The `:full` image bakes them into `/opt/envs` and `/opt/src`. `app/manager.py` `env_dir()`/`src_dir()` look in `/data` first, then `/opt`.
    - Each one is a separate process: `workers/<name>_worker.py`, a stdlib HTTP server on `127.0.0.1:8100+i`, built on `workers/common.py`.
    - `WorkerProcessEngine` in `app/engines/worker.py` is the client. `WorkerManager` starts workers on demand, keeps at most `MAX_ACTIVE_WORKERS` GPU workers alive (LRU eviction), and stops idle ones.
- **Engine manager**: `app/manager.py` holds `CATALOG` (per engine: licenses, weight repos, notices) and `EngineManager` (install, weight download, verify, removal as background jobs with log buffers). `/ui` offers only four actions per engine: Install (`POST .../setup`, env plus weights, also repairs), Test (`.../verify`), Uninstall (`DELETE /admin/engines/<name>`) and Enable/Disable (`.../enabled`, stored in `/data/disabled.json`). The finer endpoints (`install`, `weights`, `env`, `unload`) are for scripts and development. `app/admin.py` exposes it under `/admin` and serves `app/static/index.html` at `/ui` (one file, vanilla JS, no build step). An env counts as installed only when `$ENV/.chorus-installed` exists. Worker engines are always registered; `TTSService.unavailable` is the one place that decides whether an engine can be used: it must be in `ENGINES`, enabled, installed, and have its license accepted where required (`consent_given`: `/data/consent.json` or `ACCEPT_LICENSES`).
- Worker code runs **only inside its own venv**. Never import `app.*` from `workers/`, and never import a worker from `app/`. They share only the JSON protocol documented at the top of `workers/common.py`. Audio crosses that boundary as base64 float32 mono; reference clips cross as wav file paths under `/data/tmp/refs`.

## Invariants and gotchas

- **MCP is Streamable HTTP only**, mounted at `/mcp`. The installed `mcp` is **2.x**: the class is `mcp.server.mcpserver.MCPServer`, not `FastMCP`. Transport options (`stateless_http`, `json_response`, `transport_security`, `max_request_body_size`) are arguments to `streamable_http_app()`, not the constructor. In `app/main.py` the MCP app is mounted at `/` **after** the FastAPI routes, so the routes win; keep that order.
- **Qwen3 batching** is a micro-batcher in `app/engines/qwen3.py`. It collects jobs for `BATCH_WAIT_MS` and makes one `generate_*` call per kind: `custom`, `clone` or `design`. A clone batch may mix reference voices, because `generate_voice_clone` takes one `VoiceClonePromptItem` per sample. Clone prompts are cached by `clone_key`; invalidate the cache when a saved voice changes (`service._invalidate`). All GPU work runs on a single-thread executor; keep it serialized.
- **Speed**: a worker returns `(wav, sr, True)` when it applied speed natively. Otherwise the main app applies ffmpeg `atempo`. Qwen3 always uses `atempo`.
- **VRAM budget**: on a 16 GB card, Qwen3 1.7B (CustomVoice + Base) and Kokoro use about 8.3 GB, which leaves room for one GPU worker. This is why `MAX_ACTIVE_WORKERS=1` is the default.
- **Docker build gotchas**:
  - The base is plain `ubuntu:24.04`, **not** `nvidia/cuda`: torch wheels bring their own CUDA and cuDNN, so a CUDA base ships them twice (+2.8 GB compressed). Nothing may rely on `/usr/local/cuda`.
  - `uv-overrides.txt` keeps `triton` (only `torch.compile` needs it) out of the main venv. Pass it to every `uv pip install` there, or torch's dependency list brings triton back.
  - Unpinned dependencies drift. When a new NumPy is ahead of numba, uv falls back to a 2021 numba that cannot build on 3.12, hence the `numba>=0.61` floors (`requirements.txt`, `f5.sh`).
  - **Install recipes** live in `scripts/engines/<env>.sh` (helpers in `_common.sh`), pinned to exact package versions and git commits. They are the single source for both the Dockerfile bake (`EXTRA_ENGINES`) and runtime installs from `/ui`; change installs there, never inline in the Dockerfile.
  - Every env uses **Python 3.12**, like the main venv. Use another version only when an engine does not work on 3.12, and say why next to `begin_env` (today: only IndexTTS-2, on 3.11).
  - uv venvs have no setuptools, and resemble-perth (Chatterbox) and openai-whisper import `pkg_resources` at runtime, so `begin_env` installs `setuptools<81`. CosyVoice and BreezyVoice also build openai-whisper with `--build-constraint setuptools<70`.
  - CosyVoice requirements are filtered to drop deepspeed, tensorrt, gradio and the web server. CosyVoice and BreezyVoice pin `ruamel.yaml<0.19`, because older HyperPyYAML crashes with 0.19 (`'Loader' object has no attribute 'max_depth'`).
  - `finish_env` links `libnvrtc.so` to the versioned file in the `nvidia-cuda-nvrtc` wheel. cuDNN 8 (torch ≤2.3 wheels, e.g. BreezyVoice) dlopens the unversioned name and otherwise kills the worker on its first conv layer.
  - Never let `onnxruntime` and `onnxruntime-gpu` land in one env: they overwrite each other's files. `breezyvoice.sh` drops the CPU one with an override.
  - BreezyVoice's G2PW opens an onnxruntime session without `providers`, which onnxruntime-gpu rejects; the worker defaults it to CPU.
  - Weight downloads use `huggingface_hub.snapshot_download` with `hf_xet` (chunk-parallel; `finish_env` installs it into every add-on env) and `HF_XET_HIGH_PERFORMANCE=1`. Each `Weights` entry in `CATALOG` must match the path and `allow_patterns` the worker actually loads, or the UI shows weights as missing.
- **Compose and publishing**: `docker-compose.yml` only *pulls and runs* `ghcr.io/mynewwish/chorus-tts:latest`. It maps host port 8555 (`CHORUS_PORT`) to container port 8000; the dev loop below maps 8000 directly. Building goes through the `docker-compose.build.yml` overlay. Releases come from `.github/workflows/publish.yml`, triggered by a `v*` tag or a manual run. It publishes `:latest` (lean: core engines, add-ons installed from `/ui`) on hosted runners, and `:full` (every add-on baked in, about 45 GB uncompressed) only on the runner named by the `FULL_RUNNER` repo variable; without it full is skipped. `scripts/publish.ps1` and `scripts/publish.sh` are the local fallback. Any new runtime setting needs a `${VAR:-default}` entry in `docker-compose.yml`, so the defaults still start with no configuration.
- **Host is Windows** (Git Bash and PowerShell), with Docker Desktop and the NVIDIA runtime. `.gitattributes` forces LF line endings. The Dockerfile also strips CR from `scripts/entrypoint.sh`.
- **Licenses differ per engine**: F5 weights are CC-BY-NC, IndexTTS-2 uses the bilibili model license plus the CC-BY-NC MaskGCT codec, and Piper is GPL-3.0. Record a license in the engine's `WorkerSpec`/class attributes, in `CATALOG` (`consent=True` when users must accept it before download or use), and in the README license table.

## Dev loop

Build once, then iterate without rebuilding by mounting source over the image. With Compose, the `docker-compose.dev.yml` overlay does exactly this (same container name, port 8000 and `chorus-tts-data` volume):

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml -f docker-compose.dev.yml up -d --build
```

Or with plain `docker run`:

```bash
docker build -t chorus-tts:lean .
W="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run -d --name chorus-tts-test --gpus all -p 8000:8000 \
  -v chorus-tts-data:/data -v "$W/app:/srv/app" -v "$W/workers:/srv/workers" -v "$W/scripts:/srv/scripts" \
  -e PUBLIC_BASE_URL=http://localhost:8000 chorus-tts:lean
```

- Restart the container after editing `app/`. A worker picks up `workers/` edits the next time it starts.
- The `chorus-tts-data` volume caches model weights, so keep it.
- Add-on envs installed from `/ui` live in the volume, so they survive container rebuilds. After editing a recipe, rebuild its env with `POST /admin/engines/<name>/install` (`/ui` only installs what is missing).
- Rebuild the image only when you change the Dockerfile or `requirements.txt`.

## Verification

A change is **done** when both smoke tests are green against a running container:

- `python scripts/smoke_test.py http://localhost:8000 <out_dir>` must end with `ALL OK`. It covers the core engines, cloning, batch requests and MCP.
- For every worker engine you touched: run Install and Test in `/ui` (or `setup` and `verify` through `/admin`); each job must end `succeeded`. Then `python scripts/smoke_extra.py http://localhost:8000 <out_dir> <engine...>` must end with `FAILURES: 0`. Engines that need license acceptance only run after someone accepts it; don't accept a license on the user's behalf.
- After changing the engine manager, `/admin` or MCP tool descriptions: `python scripts/smoke_admin.py http://localhost:8000` must end with `ALL OK`. It uninstalls and reinstalls Piper, so Piper's license must already be accepted.
- Check `docker logs chorus-tts-test` for tracebacks. After a batching change, also check that the logged `qwen3 ... batch=N` sizes are greater than 1.

Write test output (wav/mp3) to a scratch directory, never into the repo.

## Adding an engine

1. **Pick the kind.** If the engine's dependencies install into `/opt/venv` without changing torch or transformers, write an in-process engine class. Otherwise make it a worker.
2. **Worker env.** Write `scripts/engines/<env>.sh` with `begin_env`, `clone_repo` if needed, pinned installs, and `finish_env`. Add `<env>` to the full variant's `extra` list in `.github/workflows/publish.yml` and to the `-Full`/`FULL=1` lists in `scripts/publish.ps1` and `scripts/publish.sh`. Done when `POST /admin/engines/<name>/install` succeeds.
3. **Worker script.** Write `workers/<name>_worker.py`: subclass `WorkerEngine`, implement `load`, `synth` and `voices`, and call `serve(...)`. `voices()` must work without loading the model, because `--list-voices` uses it. Read model knobs from `item["options"]`.
4. **Register it.** This step is done when the engine appears in `GET /v1/models` with correct metadata. To get there:
   - Add a `WorkerSpec` in `app/engines/worker.py` with `languages`, `license`, `clone`, `instructions` and `cwd`.
   - Add the `model` aliases to `MODEL_ALIASES` and `PUBLIC_MODEL_NAMES` in `app/service.py`.
   - Add the engine name to the `ENGINES` default in `app/config.py` and `docker-compose.yml`.
   - Add an `EngineEntry` to `CATALOG` in `app/manager.py` with its licenses, weight repos, a sample sentence, and `extras` for anything it downloads outside those repos, so Uninstall removes it.
5. **Surface it.** Add its `options` to `OPTION_HINTS` in `app/mcp_server.py` if it has any (model names in the MCP tool descriptions fill in by themselves), then update the README engine table and license line, and `TEXT`/`CLONE` in `scripts/smoke_extra.py`.
6. **Verify** as described in Verification, running `smoke_extra.py` with the new engine's name.

## Status

- Verified on an RTX 4080 SUPER: Qwen3, Kokoro, Edge, cloning (one-off and saved), batching (JSON and zip) and MCP.
- Verified through the engine manager (install, weights, verify) and `smoke_extra.py`: all six add-ons.
- Chatterbox sometimes adds a second or two of babble after the sentence. It depends on the seed, not on the Python version.
- Not covered by a smoke test: `/v1/audio/languages`.
- Not exercised: `API_KEY` auth and `QWEN_ENABLE_DESIGN`.
