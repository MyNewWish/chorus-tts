# AGENTS.md

chorus-tts is a self-hosted TTS server for NVIDIA GPUs that ships as one Linux Docker image. It has an OpenAI-compatible REST API and an MCP server, served on port 8000. User-facing docs are in `README.md`; this file covers what you need in order to change the code.

## Architecture

Requests flow **API/MCP → `TTSService` → Engine → audio encode**.

- `app/api.py` (REST) and `app/mcp_server.py` (MCP tools) are thin adapters. Both build a `SpeechRequest` and call `service` in `app/service.py`. Put new behaviour in the service so both surfaces get it.
- `TTSService` owns routing: it maps a `model` alias, then the voice-name shape, to an engine, and turns a saved voice or `reference_audio` into a clone request. It also handles batching across engines and encoding through ffmpeg.
- An **engine** implements `Engine` (`app/engines/base.py`). Engines come in two kinds:
  - **In-process**: `qwen3`, `kokoro` and `edge` run inside the main venv (`/opt/venv`, Python 3.12, torch 2.8 cu128).
  - **Worker**: `chatterbox`, `indextts2`, `cosyvoice3`, `f5`, `piper` and `breezyvoice` each run in their own venv (`/opt/envs/<env>`), because they pin incompatible torch/transformers versions.
    - Each one is a separate process: `workers/<name>_worker.py`, a stdlib HTTP server on `127.0.0.1:8100+i`, built on `workers/common.py`.
    - `WorkerProcessEngine` in `app/engines/worker.py` is the client. `WorkerManager` starts workers on demand, keeps at most `MAX_ACTIVE_WORKERS` GPU workers alive (LRU eviction), and stops idle ones.
- Worker code runs **only inside its own venv**. Never import `app.*` from `workers/`, and never import a worker from `app/`. They share only the JSON protocol documented at the top of `workers/common.py`. Audio crosses that boundary as base64 float32 mono; reference clips cross as wav file paths under `/data/tmp/refs`.

## Invariants and gotchas

- **MCP is Streamable HTTP only**, mounted at `/mcp`. The installed `mcp` is **2.x**: the class is `mcp.server.mcpserver.MCPServer`, not `FastMCP`. Transport options (`stateless_http`, `json_response`, `transport_security`, `max_request_body_size`) are arguments to `streamable_http_app()`, not the constructor. In `app/main.py` the MCP app is mounted at `/` **after** the FastAPI routes, so the routes win; keep that order.
- **Qwen3 batching** is a micro-batcher in `app/engines/qwen3.py`. It collects jobs for `BATCH_WAIT_MS` and makes one `generate_*` call per kind: `custom`, `clone` or `design`. A clone batch may mix reference voices, because `generate_voice_clone` takes one `VoiceClonePromptItem` per sample. Clone prompts are cached by `clone_key`; invalidate the cache when a saved voice changes (`service._invalidate`). All GPU work runs on a single-thread executor; keep it serialized.
- **Speed**: a worker returns `(wav, sr, True)` when it applied speed natively. Otherwise the main app applies ffmpeg `atempo`. Qwen3 always uses `atempo`.
- **VRAM budget**: on a 16 GB card, Qwen3 1.7B (CustomVoice + Base) and Kokoro use about 8.3 GB, which leaves room for one GPU worker. This is why `MAX_ACTIVE_WORKERS=1` is the default.
- **Docker build gotchas**:
  - CosyVoice and BreezyVoice pin `openai-whisper==20231117`, which needs `pkg_resources`. The build passes `--build-constraint setuptools<70`.
  - CosyVoice requirements are filtered to drop deepspeed, tensorrt, gradio and the web server.
  - Each extra engine is a separate `RUN` gated by `EXTRA_ENGINES`. Changing that ARG's value re-runs every engine layer; the uv cache mount keeps the re-run tolerable.
- **Compose and publishing**: `docker-compose.yml` only *pulls and runs* `ghcr.io/mynewwish/chorus-tts:latest`. Building goes through the `docker-compose.build.yml` overlay. Releases come from `.github/workflows/publish.yml`, triggered by a `v*` tag or a manual run. It publishes `:latest` (all engines) and `:slim` (core engines). Slim builds on hosted runners. Full is about 45 GB uncompressed (worker venvs are 6–8 GB each), so it builds only on the runner named by the `FULL_RUNNER` repo variable and is skipped otherwise. `scripts/publish.ps1` and `scripts/publish.sh` are the local fallback. Any new runtime setting needs a `${VAR:-default}` entry in `docker-compose.yml`, so the defaults still start with no configuration.
- **Host is Windows** (Git Bash and PowerShell), with Docker Desktop and the NVIDIA runtime. `.gitattributes` forces LF line endings. The Dockerfile also strips CR from `scripts/entrypoint.sh`.
- **Licenses differ per engine**: F5 weights are CC-BY-NC, IndexTTS-2 uses the bilibili model license, and Piper is GPL-3.0. Record the license in the engine's `WorkerSpec`/class attributes and in the README table.

## Dev loop

Build once, then iterate without rebuilding by mounting source over the image:

```bash
docker build -t chorus-tts:latest .
MSYS_NO_PATHCONV=1 docker run -d --name chorus-tts-test --gpus all -p 8000:8000 \
  -v chorus-tts-data:/data -v "$(pwd -W 2>/dev/null || pwd)/app:/srv/app" -v "$(pwd -W 2>/dev/null || pwd)/workers:/srv/workers" \
  -e PUBLIC_BASE_URL=http://localhost:8000 chorus-tts:latest
```

- Restart the container after editing `app/`. A worker picks up `workers/` edits the next time it starts.
- The `chorus-tts-data` volume caches model weights, so keep it.
- Rebuild the image only when you change the Dockerfile or the requirements.

## Verification

A change is **done** when both smoke tests are green against a running container:

- `python scripts/smoke_test.py http://localhost:8000 <out_dir>` must end with `ALL OK`. It covers the core engines, cloning, batch requests and MCP.
- `python scripts/smoke_extra.py http://localhost:8000 <out_dir> <engine...>` must end with `FAILURES: 0` for every worker engine you touched. The first run of an engine downloads its weights, so expect minutes.
- Check `docker logs chorus-tts-test` for tracebacks. After a batching change, also check that the logged `qwen3 ... batch=N` sizes are greater than 1.

Write test output (wav/mp3) to a scratch directory, never into the repo.

## Adding an engine

1. **Pick the kind.** If the engine's dependencies install into `/opt/venv` without changing torch or transformers, write an in-process engine class. Otherwise make it a worker.
2. **Worker env.** Add a gated `RUN` block to the Dockerfile that creates `/opt/envs/<env>`, and add the name to the `EXTRA_ENGINES` default in both the Dockerfile and `docker-compose.yml`. Done when `docker run --rm --entrypoint /opt/envs/<env>/bin/python chorus-tts:latest -c "import <pkg>"` succeeds.
3. **Worker script.** Write `workers/<name>_worker.py`: subclass `WorkerEngine`, implement `load`, `synth` and `voices`, and call `serve(...)`. `voices()` must work without loading the model, because `--list-voices` uses it. Read model knobs from `item["options"]`.
4. **Register it.** This step is done when the engine appears in `GET /v1/models` with correct metadata. To get there:
   - Add a `WorkerSpec` in `app/engines/worker.py` with `languages`, `license`, `clone`, `instructions` and `cwd`.
   - Add the `model` aliases to `MODEL_ALIASES` and `PUBLIC_MODEL_NAMES` in `app/service.py`.
   - Add the engine name to the `ENGINES` default in `app/config.py`.
5. **Surface it.** Update the MCP tool docstrings that list model names (`app/mcp_server.py`), the README engine table and license line, and `TEXT`/`CLONE` in `scripts/smoke_extra.py`.
6. **Verify** as described in Verification, running `smoke_extra.py` with the new engine's name.

## Status

- Verified on an RTX 4080 SUPER: Qwen3, Kokoro, Edge, cloning (one-off and saved), batching (JSON and zip) and MCP.
- Written but not yet verified end to end: the six worker engines, and the model/language listing endpoints (`/v1/models`, `/v1/models/{id}`, `/v1/audio/languages`, MCP `list_models`). Their APIs were written from the upstream docs, so expect fixes when you first run them.
- Not exercised: `API_KEY` auth and `QWEN_ENABLE_DESIGN`.
