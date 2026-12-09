# chorus-tts

Many TTS engines, one voice: a self-hosted text-to-speech service for NVIDIA GPUs, packaged as one Linux Docker image.

* **OpenAI-compatible** `POST /v1/audio/speech` (drop-in for the OpenAI SDK).
* **MCP server** over Streamable HTTP at `/mcp`. There is no stdio transport.
* **Batching**: `POST /v1/audio/speech/batch`. Qwen3-TTS requests, including chunks of long texts and concurrent single requests, are grouped into batched GPU `generate` calls.
* **Voice cloning**: zero-shot cloning from a 3–10 s reference clip, either ad hoc or saved as a named voice.

| Engine | `model` | Runs on | Cloning | Notes |
|---|---|---|---|---|
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 12Hz 1.7B/0.6B | `qwen3-tts` | GPU | ✅ (Base model) | 10 languages, 9 built-in speakers, `instructions` style control, optional VoiceDesign |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | `kokoro` | GPU | ❌ | Very fast, about 50 preset voices (en/es/fr/hi/it/ja/pt/zh) |
| [Edge TTS](https://github.com/rany2/edge-tts) | `edge-tts` | Microsoft cloud | ❌ | 300+ neural voices, needs internet |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) (multilingual v3) | `chatterbox` | GPU worker | ✅ | 23 languages; `options.exaggeration` / `cfg_weight` for emotion. Project archived Aug 2026 |
| [IndexTTS-2](https://github.com/index-tts/index-tts) | `indextts2` | GPU worker | ✅ | zh/en; emotion from `instructions` or `options.emo_vector` |
| [Fun-CosyVoice3 0.5B](https://github.com/FunAudioLLM/CosyVoice) | `cosyvoice3` | GPU worker | ✅ | Multilingual + Chinese dialects; `instructions` (e.g. "请用广东话表达") |
| [F5-TTS v1](https://github.com/SWivid/F5-TTS) | `f5-tts` | GPU worker | ✅ | en/zh flow matching |
| [BreezyVoice](https://huggingface.co/MediaTek-Research/BreezyVoice-300M) (MediaTek "Breeze" TTS) | `breezyvoice` | GPU worker | ✅ | Taiwanese Mandarin; inline bopomofo overrides like `好[:ㄏㄠ3]` |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) | `piper` | CPU worker | ❌ | Hundreds of light voices (`en_US-lessac-medium` …), downloaded on first use |

`tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` route to `DEFAULT_ENGINE` (default `qwen3`). The voice can also choose the engine:
`*Neural` → Edge, `af_heart`-style → Kokoro, `en_US-lessac-medium`-style → Piper, a saved clone name → Qwen3 clone.
A saved cloned voice also works with any cloning engine: `{"model": "chatterbox", "voice": "alice"}`.

### Isolated worker engines

Chatterbox, IndexTTS-2, CosyVoice 3, F5-TTS, BreezyVoice and Piper pin incompatible torch/transformers versions. Each one lives in its own Python environment (`/opt/envs/<name>`) and runs as a local worker process that the API talks to over 127.0.0.1.

* Workers start on first use. The first start downloads that engine's weights, so it can take minutes.
* To fit a 16 GB GPU next to Qwen3 and Kokoro, only `MAX_ACTIVE_WORKERS` (default 1) GPU workers stay loaded. Starting another one evicts the least-recently-used idle worker.
* A worker idle for `WORKER_IDLE_SECONDS` (default 900) is stopped.
* `PRELOAD_ENGINES=qwen3,kokoro,edge,chatterbox` keeps a worker loaded from startup.
* Build a smaller image by choosing engines: `--build-arg EXTRA_ENGINES="chatterbox piper"` (names: `chatterbox indextts cosyvoice f5 piper breezyvoice`).
* Engine-specific knobs go in `options`, for example `{"options": {"exaggeration": 0.7, "cfg_weight": 0.3}}` for Chatterbox, `{"emo_vector": [0,0,0.8,0,0,0,0,0]}` for IndexTTS-2, `{"nfe_step": 32}` for F5, `{"speaker_id": 3}` for Piper, or `{"seed": 42}` for any of them.

**Licenses differ per engine.** F5-TTS weights are CC-BY-NC (non-commercial). IndexTTS-2 uses the bilibili model license. Piper is GPL-3.0. Qwen3-TTS, Kokoro, CosyVoice and BreezyVoice are Apache-2.0. Chatterbox is MIT. Check these before commercial use.

## Run

Requirements: an NVIDIA GPU (about 10 GB VRAM for the defaults), the NVIDIA driver, and Docker with the NVIDIA Container Toolkit. The image is private on GHCR, so log in once with a token that has `read:packages`:

```bash
docker login ghcr.io
```

Then start it with Compose, which pulls the published image and runs it with defaults:

```bash
docker compose up -d
curl localhost:8000/health
```

Or with plain `docker run`:

```bash
docker run -d --name chorus-tts --gpus all -p 8000:8000 -v chorus-tts-data:/data --restart unless-stopped ghcr.io/mynewwish/chorus-tts:latest
```

* No configuration is required.
* The first start downloads about 10 GB of weights for Qwen3 and Kokoro into the `chorus-tts-data` volume. Readiness is reported on `/health` and in the container health status.
* Other engines download their weights on first use.
* `restart: unless-stopped` brings the container back after a reboot.
* Override any setting with environment variables (see [Configuration](#configuration-env)), or with a `.env` file next to `docker-compose.yml`, for example `CHORUS_PORT=9000`, `API_KEY=...`, `QWEN_MODEL_SIZE=0.6B`.

## Build and publish

There are two image variants:

| Tag | Engines |
|---|---|
| `:latest`, `:<version>` | all nine (largest; one extra Python environment per worker engine) |
| `:slim`, `:<version>-slim` | Qwen3, Kokoro, Edge (the in-process engines only) |

### With GitHub Actions

`.github/workflows/publish.yml` builds both variants and pushes them to `ghcr.io/mynewwish/chorus-tts`, using the built-in `GITHUB_TOKEN` (no personal token needed).

* **Release:** push a version tag, which publishes `:1.0.0` and `:latest`, plus `:1.0.0-slim` and `:slim`:

  ```bash
  git tag v1.0.0 && git push origin v1.0.0
  ```
* **Manual:** Actions → *Publish image* → *Run workflow*, then pick `both`, `full` or `slim`.
* **Runners:**
  * **Slim** builds on GitHub-hosted `ubuntu-latest`, after the workflow frees preinstalled tooling.
  * **Full** is about 45 GB uncompressed: one 6–8 GB Python environment per worker engine. Building it needs about 60 GB of free disk, which free hosted runners don't have. It builds only when the repository variable `FULL_RUNNER` names a runner that has the space: a self-hosted Linux runner (WSL Ubuntu next to Docker works) or a larger-runner label. Without that variable, full is skipped with a warning. You can also publish full from your machine with the scripts below.
* **Cost:** private repos spend Actions minutes. The full build takes roughly 30–60 minutes.

### From your machine

1. **Log in to the registry** (once). GHCR needs a token with `write:packages`:

   ```bash
   gh auth refresh -h github.com -s write:packages
   gh auth token | docker login ghcr.io -u <github-login> --password-stdin
   ```

2. **Build and push.** The scripts tag the image `:<git-sha>`, `:latest` and, if `VERSION` is set, `:<version>`:

   ```powershell
   ./scripts/publish.ps1 -Version 1.0.0        # Windows / PowerShell
   ```
   ```bash
   VERSION=1.0.0 scripts/publish.sh            # Linux / macOS
   ```

   Options:
   * `-NoPush` / `NO_PUSH=1` builds and tags without pushing.
   * `-ExtraEngines "chatterbox piper"` / `EXTRA_ENGINES=...` builds a smaller image.
   * `-Image docker.io/<user>/chorus-tts` / `IMAGE=...` uses another registry.

3. **Check it** on any GPU host with `docker compose pull && docker compose up -d`.

The `org.opencontainers.image.source` label links the GHCR package to this repo, so the package inherits the repo's (private) visibility. To make it public, change the visibility in the package settings on GitHub.

To build from source without publishing:

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build
```

To bake the Qwen3 and Kokoro weights into the image (bigger image, no download on first start), add `--build-arg PRELOAD_WEIGHTS=1`.

## OpenAI-compatible API

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

client.audio.speech.create(model="tts-1", voice="Ryan", input="Hello there!").write_to_file("a.mp3")
client.audio.speech.create(model="kokoro", voice="af_heart", input="Fast and light.").write_to_file("b.mp3")
client.audio.speech.create(model="edge-tts", voice="zh-CN-XiaoxiaoNeural", input="你好").write_to_file("c.mp3")
# Style control (Qwen3 CustomVoice); same field as gpt-4o-mini-tts
client.audio.speech.create(model="qwen3-tts", voice="Vivian", input="I can't believe it!",
                           instructions="very excited, slightly fast").write_to_file("d.mp3")
```

Body fields: `model, input, voice, response_format (mp3|opus|aac|flac|wav|pcm), speed (0.25–4), instructions`.
Extensions: `language`, `reference_audio` (base64, data URI or URL), `reference_text`, `voice_design`.

### Voice cloning

```bash
# one-off clone: multipart upload
curl -X POST localhost:8000/v1/audio/speech/clone \
  -F input="This is my cloned voice." -F reference_audio=@me.wav \
  -F reference_text="Exact words spoken in me.wav" -o out.mp3

# save a reusable voice, then use it like any preset
curl -X POST localhost:8000/v1/audio/voices -F name=alice -F audio=@alice.wav \
  -F reference_text="Exact words spoken in alice.wav" -F language=en
curl localhost:8000/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model":"tts-1","voice":"alice","input":"Hi, I am Alice."}' -o alice.mp3
```

A `reference_text` transcript gives clearly better clones. Without it, only the speaker embedding is used (`x_vector_only_mode`).
Saved voices are stored under `/data/voices`. Manage them with `GET /v1/audio/voices` and `DELETE /v1/audio/voices/{name}`.

### Batch

```bash
curl localhost:8000/v1/audio/speech/batch -H 'content-type: application/json' -d '{
  "output": "json",
  "items": [
    {"id": "1", "input": "First line",  "voice": "Ryan"},
    {"id": "2", "input": "Second line", "voice": "Vivian", "language": "en"},
    {"id": "3", "input": "Third line",  "voice": "alice"},
    {"id": "4", "input": "Edge line",   "model": "edge-tts", "voice": "en-US-AriaNeural"}
  ]}'
```

`output: "json"` returns base64 audio per item. `output: "zip"` returns an archive plus `manifest.json`. A failed item does not fail the whole batch.
Items are grouped by engine. Qwen3 items are fused into GPU batches of `MAX_BATCH_SIZE`. Clone items are batched per reference voice.

### Models, languages and voices

```bash
curl localhost:8000/v1/models              # every model: description, license, languages, voice_clone, instructions, loaded
curl localhost:8000/v1/models/cosyvoice3   # one model (aliases like tts-1 resolve to DEFAULT_ENGINE)
curl localhost:8000/v1/audio/languages     # language code -> models that support it
curl "localhost:8000/v1/audio/voices?engine=kokoro&language=en-GB"   # filter by engine and/or language
curl "localhost:8000/v1/audio/voices?engine=clone"                   # saved cloned voices only
```

Edge and Piper languages come from their voice catalogs. The other engines report a fixed list.

Other endpoints: `GET /health`, `GET /docs` (OpenAPI UI).

## MCP (Streamable HTTP)

Endpoint: `http://<host>:8000/mcp` (stateless, JSON responses). Example client config:

```json
{ "mcpServers": { "chorus-tts": { "type": "http", "url": "http://localhost:8000/mcp",
  "headers": { "Authorization": "Bearer <API_KEY>" } } } }
```

Claude Code: `claude mcp add --transport http chorus-tts http://localhost:8000/mcp`

Tools: `text_to_speech`, `clone_voice_speech`, `design_voice_speech`, `batch_text_to_speech`, `list_models` (optionally filtered by language), `list_voices` (by engine and/or language), `register_voice`, `delete_voice`.
Each result includes a JSON summary with a download URL under `/files/...`. Unless `include_audio=false`, the result also includes an MCP `audio` content block.
Set `PUBLIC_BASE_URL` so the URLs are absolute and reachable by the client.

## Configuration (env)

| Var | Default | |
|---|---|---|
| `ENGINES` | `qwen3,kokoro,edge` | Engines to enable |
| `DEFAULT_ENGINE` | `qwen3` | Engine used for `tts-1` and similar model names |
| `QWEN_MODEL_SIZE` | `1.7B` | `1.7B` or `0.6B` (CustomVoice + Base) |
| `QWEN_ENABLE_DESIGN` | `false` | Also load 1.7B VoiceDesign |
| `QWEN_ATTN` | `sdpa` | `flash_attention_2` if you install flash-attn |
| `QWEN_DEFAULT_SPEAKER` | `Ryan` | |
| `MAX_BATCH_SIZE` | `8` | Max sequences per GPU generate call |
| `BATCH_WAIT_MS` | `30` | How long the batcher waits to collect requests |
| `MAX_CHUNK_CHARS` | `300` | Long text is split at sentences into chunks of this size |
| `MAX_BATCH_ITEMS` | `64` | Max items per batch HTTP/MCP request |
| `API_KEY` | – | If set, `Authorization: Bearer` (or `X-API-Key`) is required on `/v1` and `/mcp` |
| `PUBLIC_BASE_URL` | – | Absolute base for `/files` links returned by MCP |
| `OUTPUT_TTL_SECONDS` | `86400` | How long generated files are kept |
| `PRELOAD_ENGINES` | `qwen3,kokoro,edge` | Engines loaded at startup; others load on first request |
| `MAX_ACTIVE_WORKERS` | `1` | GPU worker engines kept loaded at once (LRU eviction) |
| `WORKER_IDLE_SECONDS` | `900` | Stop a worker after this much idle time (0 = never) |
| `WORKER_START_TIMEOUT` | `1800` | Seconds to wait for a worker's first start (includes weight download) |
| `CHATTERBOX_VARIANT` | `multilingual` | `multilingual`, `english` or `turbo` (turbo needs a reference voice) |
| `PIPER_DEFAULT_VOICE` | `en_US-lessac-medium` | |
| `INDEXTTS_MODEL` / `COSYVOICE_MODEL` / `BREEZYVOICE_MODEL` / `F5_MODEL` | see workers | Override checkpoints |

`/health` and `/files/<random-id>` stay unauthenticated. File names are random UUIDs.
