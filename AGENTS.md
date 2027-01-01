# AGENTS.md

chorus-tts is a self-hosted TTS, speech-to-text and sound-effects server for NVIDIA GPUs that ships as one Linux Docker image. It has an OpenAI-compatible REST API and an MCP server, served on port 8000. User-facing docs are in `README.md`; the human build, dev-loop and publish workflow is in `DEVELOPMENT.md`; this file covers what you need in order to change the code.

## Architecture

Requests flow **API/MCP → `TTSService` → Engine → audio encode**.

- `app/api.py` (REST) and `app/mcp_server.py` (MCP tools) are thin adapters. Both build a `SpeechRequest` or `SoundRequest` (transcription passes the open file or a link) and call `service` in `app/service.py`. Put new behaviour in the service so both surfaces get it.
- `TTSService` owns routing: it maps a `model` alias, then the voice-name shape, to an engine, and turns a saved voice or `reference_audio` into a clone request. It also runs batches (`_batch`: one job per engine, so each model loads once; results keep the item order) and encodes through ffmpeg.
- Engines have a `kind`: `speech`, `sound` or `asr`. Each kind has its own entry points: `speak`/`speak_batch`, `sound`/`sound_batch` (`/v1/audio/sound-effects`) and `transcribe` (`/v1/audio/transcriptions`); `_check_kind` rejects a model of another kind and names the right endpoint. Speech audio is mono; sound engines set `stereo` in the worker and return `(samples, channels)`. ASR workers get a 16 kHz mono wav path in `item["audio"]`, with the samples to transcribe in `start` and `stop`, and return a dict with `text`, `language` (None when the model does not say) and, when asked with `timestamps`, `words`.
- An **engine** implements `Engine` (`app/engines/base.py`). Engines come in two kinds:
  - **In-process**: only `edge` (online), in the main venv (`/opt/venv`). That venv has no torch; keep it that way, it is what makes the image small.
  - **Worker**: all others run in their own venvs, because they pin incompatible torch/transformers versions. Engines share an env where they can: `core` (`qwen3`, `kokoro`), `stableaudio` (both sound engines), `qwen3asr` (both sizes), `whisper` (three sizes) and `onnxasr` (speech to text on the CPU). The default image ships **none** of them; users install them at runtime from `/ui` into `/data/envs/<env>` (source checkouts in `/data/src`). The `:full` image bakes them into `/opt/envs` and `/opt/src`. `app/manager.py` `env_dir()`/`src_dir()` look in `/data` first, then `/opt`.
    - Each engine is a separate process: `workers/<name>_worker.py` (one script per env where its engines differ only in the model; `WORKER_ENGINE` names the engine), a stdlib HTTP server on `127.0.0.1:8100+i`, built on `workers/common.py`.
    - `WorkerProcessEngine` in `app/engines/worker.py` is the client. `WorkerManager` is the GPU queue; see below.
- **GPU queue** (`WorkerManager.submit`): the only way to run a worker. Requests wait per engine, and at most `MAX_ACTIVE_WORKERS` engines are on the GPU. When an engine's queue is empty it is *parked*: `POST /park` moves its model to system memory (`GPU_IDLE_SECONDS` delays this), and `/unpark` brings it back. It is stopped after `WORKER_IDLE_SECONDS`, or earlier when system memory runs low. The GPU is shared with other programs, so `_wait_for_gpu` checks free memory first and raises `BusyError` (HTTP 503). CPU workers (`gpu=False`) skip all this. Start, stop, park and unpark only while holding the manager's lock; from other modules call `WorkerManager.stop(w)`, not `w.stop()`.
- **Long recordings** (`WorkerProcessEngine.transcribe`): `split_at_pauses` cuts them into pieces of at most `WorkerSpec.piece_seconds`, and each piece is a job of its own, so other engines get turns. One piece is always queued ahead; without it the model would leave the GPU after every piece. Later pieces retry when the GPU is full, so that the finished ones are not lost. Parakeet has 30 s pieces because with 60 s it can skip speech after a long silence.
- **Word times and subtitles**: workers return `words` whose texts join to the transcript; `app/subtitles.py` merges parts of words and makes readable segments, for all engines. Whisper and the onnx-asr models time words themselves. Qwen3-ASR needs Qwen3-ForcedAligner (11 languages): `two_passes` sends the pieces again with their text in `align`, after all of them are transcribed, because the worker keeps only one of the two models on the GPU.
- **Default speech-to-text engine**: `qwen3-asr`, else the first usable one in the order of `SPECS`. `whisper-1` means that default, not Whisper.
- **Saved voices** without a transcript get one from the default speech-to-text engine (`create_voice`). Any problem there only leaves the voice without a transcript.
- **Links** (`app/links.py`; to text in `transcribe`, to a video file in `download_video`): yt-dlp and QuickJS are two downloaded programs in `/data/yt-dlp`, not an engine and not Python packages. yt-dlp must only run through `_public_proxy`, which refuses non-public addresses on every connection; checking the link alone would miss redirects. The proxy also counts the bytes for the size limit. Keep protocols that would go around it (rtmp) out of `--format`, keep yt-dlp from finding ffmpeg (it can open connections of its own; `join_video` joins picture and sound afterwards), and keep our environment, which holds secrets, away from it.
- **Own files**: a `/files/` link is read from disk (`own_file`), never fetched: inside the container the public address usually does not work. It needs no yt-dlp.
- **History** (`app/history.py`, `/data/history.db`): `TTSService` records every result and failure, so a new way to create something must be recorded there too. `source` tells MCP, API and tests apart; tests are not recorded. Only MCP results and videos have a file (`save_output`); the API returns its audio without saving it.
- **Client gone**: neither FastAPI nor the MCP library cancels a request when its client disconnects. Transcription, also of a saved voice, goes through `until_disconnect` (`app/disconnect.py`). `request.is_disconnected()` does not work behind the auth middleware.
- **Parking** (`workers/common.py`): the default `park` walks the engine object and moves every torch module and tensor it finds. onnxruntime sessions on the GPU cannot move; list them in `onnx_sessions()`, so they are closed and reopened (without that, BreezyVoice kept 2.5 GB). CTranslate2 (Whisper) is not torch: its worker overrides `park`/`unpark`, and always reports 0 `gpu_bytes`, so its `gpu_gb` must be right. A parked worker should hold about 350 MB, the CUDA context; check that for a new engine. `move_off_gpu` also frees cuBLAS's workspace: it sits in PyTorch's cache and otherwise pins the block around it (3.4 GB after a long recording).
- **Memory of Qwen3-ASR**: its worker shrinks the encoder's convolution batches and computes only the last position's scores. Without both, 5 minutes in one piece needed 8.7 GB instead of 4.9 GB.
- **Engine manager**: `app/manager.py` holds `CATALOG` (per engine: licenses, weight repos, notices) and `EngineManager` (install, weight download, verify, removal as background jobs with log buffers). `POST /admin/jobs/<id>/cancel` cancels the job's asyncio task, so every step must stop its own work on `CancelledError`: recipes and downloads (`app/fetch.py`) are child processes for that reason. A download counts as done only by its marker, never by the files present (`Weights.unfinished`). `/ui` offers only four actions per engine: Install (`POST .../setup`, env plus weights, also repairs), Test (`.../verify`), Uninstall (`DELETE /admin/engines/<name>`) and Enable/Disable (`.../enabled`, stored in `/data/disabled.json`). The finer endpoints (`install`, `weights`, `env`, `unload`) are for scripts and development. `app/admin.py` exposes it under `/admin` and serves `app/static/index.html` at `/ui` (one file, vanilla JS, no build step). An env counts as installed only when `$ENV/.chorus-installed` exists; an engine in a shared env also needs its own weights (`is_installed`; weights that several engines list, like the Qwen aligner, do not count), and Uninstall keeps the env and such weights while another engine uses them. Worker engines are always registered; `TTSService.unavailable` is the one place that decides whether an engine can be used: it must be in `ENGINES`, enabled, installed, and have its license accepted where required (`consent_given`: `/data/consent.json` or `ACCEPT_LICENSES`).
- **Hugging Face token** for gated weights (`EngineEntry.gated`): saved in `/ui` to `/data/hf_token`, else `HF_TOKEN`. Never return or log it. Only gated engines' workers get it in their environment; install recipes never do.
- Worker code runs **only inside its own venv**. Never import `app.*` from `workers/`, and never import a worker from `app/`. They share only the JSON protocol documented at the top of `workers/common.py`. Audio crosses that boundary as base64 float32 mono; reference clips cross as wav file paths under `/data/tmp/refs`, and recordings to transcribe as a wav path in a temporary folder that is deleted afterwards.

## Invariants and gotchas

- **MCP is Streamable HTTP only**, mounted at `/mcp`. The installed `mcp` is **2.x**: the class is `mcp.server.mcpserver.MCPServer`, not `FastMCP`. Transport options (`stateless_http`, `json_response`, `transport_security`, `max_request_body_size`) are arguments to `streamable_http_app()`, not the constructor. In `app/main.py` the MCP app is mounted at `/` **after** the FastAPI routes, so the routes win; keep that order.
- **Qwen3 batching** has two halves. `WorkerSpec.batches` makes the queue wait `BATCH_WAIT_MS` and send all waiting requests in one call; `workers/qwen3_worker.py` then makes one `generate_*` call per checkpoint (`custom`, `base`, `design`) and `MAX_BATCH_SIZE`. Only one checkpoint is on the GPU at a time. A clone batch may mix reference voices, because `generate_voice_clone` takes one `VoiceClonePromptItem` per sample. Clone prompts are cached by reference file; the file name contains a hash of the clip, so a changed voice never hits an old entry.
- **Speed**: a worker returns `(wav, sr, True)` when it applied speed natively. Otherwise the main app applies ffmpeg `atempo`. Qwen3 always uses `atempo`.
- **VRAM budget**: `WorkerSpec.gpu_gb` is the size of the model alone, measured (`torch.cuda.memory_allocated`); it is only used until the worker has reported its own. IndexTTS-2 is the largest with 6.8 GB.
- **Never fall back to Edge silently** (`TTSService.default_engine`): it sends the text to Microsoft.
- **Docker build gotchas**:
  - The base is plain `ubuntu:24.04`, **not** `nvidia/cuda`: torch wheels bring their own CUDA and cuDNN, so a CUDA base ships them twice (+2.8 GB compressed). Nothing may rely on `/usr/local/cuda`.
  - `NO_TRITON` in `_common.sh` is a uv override that keeps `triton` (only `torch.compile` needs it) out of an env. Pass it to every `uv pip install` of a recipe that uses it, or torch's dependency list brings triton back.
  - `.env` can hold secrets; `.dockerignore` keeps it out of the image.
  - Unpinned dependencies drift. When a new NumPy is ahead of numba, uv falls back to a 2021 numba that cannot build on 3.12, hence the `numba>=0.61` floors (`core.sh`, `f5.sh`).
  - **Install recipes** live in `scripts/engines/<env>.sh` (helpers in `_common.sh`), pinned to exact package versions and git commits. They are the single source for both the Dockerfile bake (`EXTRA_ENGINES`) and runtime installs from `/ui`; change installs there, never inline in the Dockerfile.
  - Every env uses **Python 3.12**, like the main venv. Use another version only when an engine does not work on 3.12, and say why next to `begin_env` (today: only IndexTTS-2, on 3.11).
  - uv venvs have no setuptools, and resemble-perth (Chatterbox) and openai-whisper import `pkg_resources` at runtime, so `begin_env` installs `setuptools<81`. CosyVoice and BreezyVoice also build openai-whisper with `--build-constraint setuptools<70`.
  - Stable Audio: `stable-audio-tools` needs Python 3.10, so Open 1.0 runs through diffusers and Small-SFX through the `stable-audio-3` library, whose torch 2.7.1 pin is overridden to 2.8.
  - CosyVoice requirements are filtered to drop deepspeed, tensorrt, gradio and the web server. CosyVoice and BreezyVoice pin `ruamel.yaml<0.19`, because older HyperPyYAML crashes with 0.19 (`'Loader' object has no attribute 'max_depth'`).
  - Qwen3-ASR has its own env (both sizes), because `qwen-asr` and `qwen-tts` pin different transformers versions.
  - `finish_env` links `libnvrtc.so` to the versioned file in the `nvidia-cuda-nvrtc` wheel. cuDNN 8 (torch ≤2.3 wheels, e.g. BreezyVoice) dlopens the unversioned name and otherwise kills the worker on its first conv layer.
  - Never let `onnxruntime` and `onnxruntime-gpu` land in one env: they overwrite each other's files. `breezyvoice.sh` drops the CPU one with an override.
  - BreezyVoice's G2PW opens an onnxruntime session without `providers`, which onnxruntime-gpu rejects; the worker defaults it to CPU.
  - `HF_HUB_DISABLE_SHARED_BLOBS=1` (Dockerfile) keeps each model's files inside its own cache folder. Without it, huggingface_hub 2.x moves them to a shared `hub/blobs` store, and Uninstall would delete only links.
  - Weight downloads use `huggingface_hub.snapshot_download` with `hf_xet` (chunk-parallel; `finish_env` installs it into every add-on env) and `HF_XET_HIGH_PERFORMANCE=1`. Each `Weights` entry in `CATALOG` must match the path and `allow_patterns` the worker actually loads, or the UI shows weights as missing.
- **Compose and publishing**: `docker-compose.yml` only *pulls and runs* `ghcr.io/mynewwish/chorus-tts:latest`. It maps host port 8555 (`CHORUS_PORT`) to container port 8000; the dev loop below maps 8000 directly. Building goes through the `docker-compose.build.yml` overlay. Releases come from `.github/workflows/publish.yml`, triggered by a `v*` tag or a manual run. It publishes `:latest` (lean: engines installed from `/ui`) on hosted runners, and `:full` (every engine env baked in, about 50 GB uncompressed; weights are not) only on the runner named by the `FULL_RUNNER` repo variable; without it full is skipped. `scripts/publish.ps1` and `scripts/publish.sh` are the local fallback. Any new runtime setting needs a `${VAR:-default}` entry in `docker-compose.yml`, so the defaults still start with no configuration.
- **Host is Windows** (Git Bash and PowerShell), with Docker Desktop and the NVIDIA runtime. `.gitattributes` forces LF line endings. The Dockerfile also strips CR from `scripts/entrypoint.sh`.
- **Licenses differ per engine**: F5 weights are CC-BY-NC, IndexTTS-2 uses the bilibili model license plus the CC-BY-NC MaskGCT codec, Piper is GPL-3.0, the Stable Audio weights use the Stability AI Community License, SenseVoice the FunASR Model License, and Parakeet CC-BY-4.0 (attribution). Record a license in the engine's `WorkerSpec`/class attributes, in `CATALOG` (`consent=True` when users must accept it before download or use), and in the README license table.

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
- Engine envs installed from `/ui` live in the volume, so they survive container rebuilds. After editing a recipe, rebuild its env with `POST /admin/engines/<name>/install` (`/ui` only installs what is missing).
- Rebuild the image only when you change the Dockerfile or `requirements.txt`.

## Verification

A change is **done** when both smoke tests are green against a running container:

- `python scripts/smoke_test.py http://localhost:8000 <out_dir>` must end with `ALL OK`. It needs Qwen3 and Kokoro installed and covers cloning, batches (also with several models), the GPU being free afterwards, and MCP.
- For every worker engine you touched (ASR engines: `smoke_asr.py` below instead of `smoke_extra.py`): run Install and Test in `/ui` (or `setup` and `verify` through `/admin`); each job must end `succeeded`. Then `python scripts/smoke_extra.py http://localhost:8000 <out_dir> <engine...>` must end with `FAILURES: 0`. Engines that need license acceptance only run after someone accepts it; don't accept a license on the user's behalf.
- After changing the engine manager, `/admin` or MCP tool descriptions: `python scripts/smoke_admin.py http://localhost:8000` must end with `ALL OK`. It uninstalls and reinstalls Piper, so Piper's license must already be accepted. It also deletes all generated files and job logs, and `smoke_test.py` replaces the saved voice `testvoice`: use a separate data volume when another server uses `chorus-tts-data`.
- After changing speech to text: `docker exec chorus-tts-test python scripts/smoke_asr.py http://localhost:8000 /tmp/asr` must end with `ALL OK`; add the engine name as third argument for another engine than `qwen3-asr`. It needs Kokoro, Qwen3-TTS and the ASR engine, and disables all ASR engines for a moment.
- After changing the history or how results are saved: `docker exec chorus-tts-test python scripts/smoke_history.py http://localhost:8000` must end with `ALL OK`. It needs Kokoro and `qwen3-asr`, and deletes all generated files and the history.
- After changing `app/links.py`: `docker exec chorus-tts-test python scripts/smoke_links.py http://localhost:8000` must end with `ALL OK`. It needs the internet and reinstalls the add-on.
- Check `docker logs chorus-tts-test` for tracebacks. After a batching change, also check that the logged `qwen3 ... batch=N` sizes are greater than 1.

Write test output (wav/mp3) to a scratch directory, never into the repo.

## Adding an engine

1. **Pick the kind.** Anything that runs a model is a worker. Only an online service with light dependencies is in-process.
2. **Worker env.** Add its measured size to `ENV_GB` in `app/manager.py`. Write `scripts/engines/<env>.sh` with `begin_env`, `clone_repo` if needed, pinned installs, and `finish_env`. Add `<env>` to the full variant's `extra` list in `.github/workflows/publish.yml` and to the `-Full`/`FULL=1` lists in `scripts/publish.ps1` and `scripts/publish.sh`. Done when `POST /admin/engines/<name>/install` succeeds.
3. **Worker script.** Write `workers/<name>_worker.py`: subclass `WorkerEngine`, implement `load`, `synth` and `voices`, and call `serve(...)`. `voices()` must work without loading the model, because `--list-voices` uses it. Read model knobs from `item["options"]`. Set `stereo` for a sound engine. Keep the model in plain attributes, so that parking finds it.
4. **Register it.** This step is done when the engine appears in `GET /v1/models` with correct metadata. To get there:
   - Add a `WorkerSpec` in `app/engines/worker.py` with `languages`, `license`, `clone`, `instructions`, `cwd` and `gpu_gb` (for sound: `kind` and `max_seconds`; ASR: use `_asr()`, with `piece_seconds`, and `two_passes` if word times need a second pass).
   - Add the `model` aliases to `MODEL_ALIASES` and `PUBLIC_MODEL_NAMES` in `app/service.py`.
   - Add the engine name to the `ENGINES` default in `app/config.py` and `docker-compose.yml`.
   - Add an `EngineEntry` to `CATALOG` in `app/manager.py` with its licenses, weight repos with their size (`gb`, shown in `/ui` before the install), a sample sentence, and `extras` for anything it downloads outside those repos, so Uninstall removes it.
5. **Surface it.** Add its `options` to `OPTION_HINTS` in `app/mcp_server.py` if it has any (model names in the MCP tool descriptions fill in by themselves), then update the README engine table and license line, and `TEXT`/`CLONE`/`SOUND` in `scripts/smoke_extra.py` (ASR engines: `scripts/smoke_asr.py`, with the engine as third argument).
6. **Verify** as described in Verification, running `smoke_extra.py` (or `smoke_asr.py` for an ASR engine) with the new engine's name.

## Status

- Verified on an RTX 4080 SUPER: Qwen3, Kokoro, Edge, cloning (one-off and saved), batching (JSON and zip) and MCP.
- Verified through the engine manager (install, weights, verify) and `smoke_extra.py`: Chatterbox, IndexTTS-2, CosyVoice 3, F5, Piper and BreezyVoice, all with parking.
- Qwen3-ASR 1.7B: install, Test, uninstall and `smoke_asr.py`, plus the OpenAI client. A 59-minute recording of Kokoro speech: 25 of 10,233 words differ, none traced to a cut, about 5 GB of GPU memory at the peak. The same with constant noise and with the pauses removed. On a 64-minute lecture 6.2% of the words differ from the human captions.
- Qwen3-ASR 0.6B, the three Whisper sizes, Parakeet and Cohere Nano: install, Test, and a short clip through text, SRT, WebVTT, word times and MCP. After the last changes to word times and parking, the long-recording and disconnect parts of `smoke_asr.py` were not run again for any engine.
- SenseVoice: never run in the server, because nobody has accepted its license there; only its model was tried, outside it.
- Stable Audio 3 Small-SFX and Open 1.0: verified the same way (single, batch, seeds, 120 s and 47 s). Small-SFX returns clipped noise below 1 s, hence the minimum.
- Windows sleep pauses Docker: a "hung" test with a wall-clock gap in the logs is usually that.
- Chatterbox sometimes adds a second or two of babble after the sentence. It depends on the seed, not on the Python version.
- Not covered by a smoke test: `/v1/audio/languages`.
- Not exercised: `API_KEY` auth and `QWEN_ENABLE_DESIGN`.
