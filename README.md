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

### Add-on engines and the engine manager (`/ui`)

Qwen3-TTS, Kokoro and Edge are built into the image. The six add-on engines (Chatterbox, IndexTTS-2, CosyVoice 3, F5-TTS, BreezyVoice, Piper) pin incompatible torch/transformers versions, so each one runs in its own Python environment as a local worker process. They are **not** in the default image: install the ones you want from the browser.

Open **http://localhost:8555/ui** (the root URL redirects there). For each engine it shows whether the environment is installed, whether the weights are downloaded, whether it is loaded, and its license. The buttons do the following:

* **Install** runs the engine's pinned recipe (`scripts/engines/<env>.sh`) into the `/data` volume, so it survives container upgrades. It takes 2–10 minutes and 0.2–8 GB per engine. The log streams live.
* **Review license…** shows the terms of engines that need acceptance (see below). Weights can't be downloaded and the engine can't run until you accept.
* **Download weights** pre-fetches the checkpoint from Hugging Face; otherwise it downloads on first use. No Hugging Face token is needed. Downloads run in parallel: several files at once (`HF_DOWNLOAD_WORKERS`), chunks of large files through `hf_xet`, all repos of an engine together, and different engines side by side.
* **Verify** loads the engine, synthesizes a sample sentence, and plays it back with the load time and real-time factor.
* **Unload**, **Remove env** and **Delete weights** free VRAM and disk.
* The **Playground** tab tries any installed engine with a voice, style instructions, speed and an optional reference clip for cloning.

The same actions are available as JSON under `/admin` (see `/docs`); `ADMIN_ENABLED=false` turns them off and leaves `/ui` read-only. Set `API_KEY` on any shared deployment: the page asks for the key and keeps it in the browser's local storage.

Calling an add-on that isn't installed returns a 400 that points to `/ui`. Once installed:

* Workers start on first use; the first start can take minutes.
* To fit a 16 GB GPU next to Qwen3 and Kokoro, only `MAX_ACTIVE_WORKERS` (default 1) GPU workers stay loaded. Starting another one evicts the least-recently-used idle worker.
* A worker idle for `WORKER_IDLE_SECONDS` (default 900) is stopped.
* `PRELOAD_ENGINES=qwen3,kokoro,edge,chatterbox` keeps a worker loaded from startup.
* Engine-specific knobs go in `options`, for example `{"options": {"exaggeration": 0.7, "cfg_weight": 0.3}}` for Chatterbox, `{"emo_vector": [0,0,0.8,0,0,0,0,0]}` for IndexTTS-2, `{"nfe_step": 32}` for F5, `{"speaker_id": 3}` for Piper, or `{"seed": 42}` for any of them.

### Licenses

| Engine | License | Acceptance in `/ui` |
|---|---|---|
| Qwen3-TTS, Kokoro, CosyVoice 3, BreezyVoice | Apache-2.0 | – |
| Chatterbox | MIT. Every output carries an imperceptible Perth watermark | notice only |
| Edge TTS | Microsoft online service: your text is sent to Microsoft | notice only |
| F5-TTS | Code MIT; **pretrained weights CC-BY-NC-4.0** (non-commercial) | required |
| IndexTTS-2 | bilibili Model Use License (separate license above 100M monthly active users), and it loads the Amphion **MaskGCT** codec, which is **CC-BY-NC-4.0** | required |
| Piper | **GPL-3.0** engine; each voice has its own dataset license | required |

For headless deployments, `ACCEPT_LICENSES=f5,indextts2,piper` (or `all`) records acceptance without the UI. Check the licenses before commercial use.

## Run

Requirements: an NVIDIA GPU (about 10 GB VRAM for the defaults), the NVIDIA driver, and Docker with the NVIDIA Container Toolkit. The image is public on GHCR, so no login is needed.

Start it with Compose, which pulls the published image and runs it with defaults:

```bash
docker compose up -d
curl localhost:8555/health
```

Or with plain `docker run`:

```bash
docker run -d --name chorus-tts --gpus all -p 8555:8000 -e PUBLIC_BASE_URL=http://localhost:8555 -v chorus-tts-data:/data --restart unless-stopped ghcr.io/mynewwish/chorus-tts:latest
```

* No configuration is required. The server listens on host port **8555** (container port 8000); change it with `CHORUS_PORT`, which also updates the default `PUBLIC_BASE_URL`.
* Open **http://localhost:8555/ui** to manage engines, try voices, and copy MCP client setup from the **Connect** tab.
* The first start downloads about 10 GB of weights for Qwen3 and Kokoro into the `chorus-tts-data` volume. Readiness is reported on `/health` and in the container health status.
* Add-on engines are installed from `http://localhost:8555/ui` (see [above](#add-on-engines-and-the-engine-manager-ui)).
* `restart: unless-stopped` brings the container back after a reboot.
* Override any setting with environment variables (see [Configuration](#configuration-env)), or with a `.env` file next to `docker-compose.yml`, for example `CHORUS_PORT=9000`, `API_KEY=...`, `QWEN_MODEL_SIZE=0.6B`.

## Build and publish

There are two image variants:

| Tag | Contents |
|---|---|
| `:latest`, `:<version>` | Qwen3, Kokoro and Edge built in; add-ons installed at runtime from `/ui` (default) |
| `:full`, `:<version>-full` | every add-on baked in, about 45 GB uncompressed; for offline or air-gapped hosts |

### With GitHub Actions

`.github/workflows/publish.yml` builds both variants and pushes them to `ghcr.io/mynewwish/chorus-tts`, using the built-in `GITHUB_TOKEN` (no personal token needed).

* **Release:** push a version tag, which publishes `:1.0.0` and `:latest`, plus `:1.0.0-full` and `:full`:

  ```bash
  git tag v1.0.0 && git push origin v1.0.0
  ```
* **Manual:** Actions → *Publish image* → *Run workflow*, then pick `both`, `lean` or `full`.
* **Runners:**
  * **Lean** (`:latest`) builds on GitHub-hosted `ubuntu-latest`, after the workflow frees preinstalled tooling.
  * **Full** is about 45 GB uncompressed: one 6–8 GB Python environment per worker engine. Building it needs about 60 GB of free disk, which free hosted runners don't have. It builds only when the repository variable `FULL_RUNNER` names a runner that has the space: a self-hosted Linux runner (WSL Ubuntu next to Docker works) or a larger-runner label. Without that variable, full is skipped with a warning. You can also publish full from your machine with the scripts below.
* **Cost:** none for this public repo: standard GitHub-hosted runners and GHCR storage are free for public repositories. The full build takes roughly 30–60 minutes on your own runner.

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
   * `-Full` / `FULL=1` bakes every add-on in and tags `:full`, `:<version>-full`, `:<sha>-full`.
   * `-ExtraEngines "chatterbox piper"` / `EXTRA_ENGINES=...` bakes only those add-ons in (names: `chatterbox indextts cosyvoice f5 piper breezyvoice`).
   * `-Image docker.io/<user>/chorus-tts` / `IMAGE=...` uses another registry.

3. **Check it** on any GPU host with `docker compose pull && docker compose up -d`.

The `org.opencontainers.image.source` label links the GHCR package to this repo. A newly created GHCR package can start out private even when the repo is public: after the first publish, open the package (repo page → *Packages* → *chorus-tts* → *Package settings*) and set *Change visibility* to **Public**, once.

To build from source without publishing:

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build
```

For development, add the `docker-compose.dev.yml` overlay as well. It mounts `app/`, `workers/` and `scripts/` over the image and serves on port 8000, so code changes need only `docker compose restart`, not a rebuild:

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml -f docker-compose.dev.yml up -d --build
```

To skip typing the `-f` flags, put `COMPOSE_FILE=docker-compose.yml;docker-compose.build.yml;docker-compose.dev.yml` in your `.env` (use `:` instead of `;` on Linux/macOS).

To bake the Qwen3 and Kokoro weights into the image (bigger image, no download on first start), add `--build-arg PRELOAD_WEIGHTS=1`.

## OpenAI-compatible API

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8555/v1", api_key="unused")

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
curl -X POST localhost:8555/v1/audio/speech/clone \
  -F input="This is my cloned voice." -F reference_audio=@me.wav \
  -F reference_text="Exact words spoken in me.wav" -o out.mp3

# save a reusable voice, then use it like any preset
curl -X POST localhost:8555/v1/audio/voices -F name=alice -F audio=@alice.wav \
  -F reference_text="Exact words spoken in alice.wav" -F language=en
curl localhost:8555/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model":"tts-1","voice":"alice","input":"Hi, I am Alice."}' -o alice.mp3
```

A `reference_text` transcript gives clearly better clones. Without it, only the speaker embedding is used (`x_vector_only_mode`).
Saved voices are stored under `/data/voices`. Manage them with `GET /v1/audio/voices` and `DELETE /v1/audio/voices/{name}`.

### Batch

```bash
curl localhost:8555/v1/audio/speech/batch -H 'content-type: application/json' -d '{
  "output": "json",
  "items": [
    {"id": "1", "input": "First line",  "voice": "Ryan"},
    {"id": "2", "input": "Second line", "voice": "Vivian", "language": "en"},
    {"id": "3", "input": "Third line",  "voice": "alice"}
  ]}'
```

`output: "json"` returns base64 audio per item. `output: "zip"` returns an archive plus `manifest.json`. A failed item does not fail the whole batch.
**A batch uses one engine.** Every item must resolve to the same engine (same `model`, or none for `DEFAULT_ENGINE`); a batch that mixes engines returns 400. Send one batch per engine instead. Qwen3 items are fused into GPU batches of `MAX_BATCH_SIZE` and may mix preset speakers and cloned voices.

### Models, languages and voices

```bash
curl localhost:8555/v1/models              # every model: description, license, languages, voice_clone, instructions, loaded
curl localhost:8555/v1/models/cosyvoice3   # one model (aliases like tts-1 resolve to DEFAULT_ENGINE)
curl localhost:8555/v1/audio/languages     # language code -> models that support it
curl "localhost:8555/v1/audio/voices?engine=kokoro&language=en-GB"   # filter by engine and/or language
curl "localhost:8555/v1/audio/voices?engine=clone"                   # saved cloned voices only
```

Edge and Piper languages come from their voice catalogs. The other engines report a fixed list.

Other endpoints: `GET /health`, `GET /docs` (OpenAPI UI).

## MCP (Streamable HTTP)

Endpoint: `http://<host>:8555/mcp` (stateless, JSON responses). The **Connect** tab in `/ui` generates ready-to-paste setup for Claude Code, Claude Desktop (through `mcp-remote`), Cursor, VS Code and curl, filled in with this server's URL and API key, and has a **Test connection** button. Example client config:

```json
{ "mcpServers": { "chorus-tts": { "type": "http", "url": "http://localhost:8555/mcp",
  "headers": { "Authorization": "Bearer <API_KEY>" } } } }
```

Claude Code: `claude mcp add --transport http chorus-tts http://localhost:8555/mcp`

Tools: `text_to_speech`, `clone_voice_speech`, `design_voice_speech`, `batch_text_to_speech`, `list_models` (optionally filtered by language), `list_voices` (by engine and/or language), `register_voice`, `delete_voice`.
Each result includes a JSON summary with a download URL under `/files/...`. Unless `include_audio=false`, the result also includes an MCP `audio` content block.
Set `PUBLIC_BASE_URL` so the URLs are absolute and reachable by the client.

## Configuration (env)

| Var | Default | |
|---|---|---|
| `ENGINES` | all nine | Engines to enable (add-ons still need installing from `/ui`) |
| `DEFAULT_ENGINE` | `qwen3` | Engine used for `tts-1` and similar model names |
| `QWEN_MODEL_SIZE` | `1.7B` | `1.7B` or `0.6B` (CustomVoice + Base) |
| `QWEN_ENABLE_DESIGN` | `false` | Also load 1.7B VoiceDesign |
| `QWEN_ATTN` | `sdpa` | `flash_attention_2` if you install flash-attn |
| `QWEN_DEFAULT_SPEAKER` | `Ryan` | |
| `MAX_BATCH_SIZE` | `8` | Max sequences per GPU generate call |
| `BATCH_WAIT_MS` | `30` | How long the batcher waits to collect requests |
| `MAX_CHUNK_CHARS` | `300` | Long text is split at sentences into chunks of this size |
| `MAX_BATCH_ITEMS` | `64` | Max items per batch HTTP/MCP request |
| `API_KEY` | – | If set, `Authorization: Bearer` (or `X-API-Key`) is required on `/v1`, `/admin` and `/mcp` |
| `ADMIN_ENABLED` | `true` | `false` disables installs, downloads and removals (`/ui` becomes read-only) |
| `ACCEPT_LICENSES` | – | Pre-accept engine licenses, e.g. `f5,indextts2,piper` or `all` |
| `HF_DOWNLOAD_WORKERS` | `8` | Files downloaded at once per Hugging Face repo |
| `HF_XET_HIGH_PERFORMANCE` | `1` | Parallel chunk downloads of large files through `hf_xet` (uses more CPU and RAM); `0` to turn off |
| `PUBLIC_BASE_URL` | – | Absolute base for `/files` links returned by MCP |
| `OUTPUT_TTL_SECONDS` | `86400` | How long generated files are kept |
| `PRELOAD_ENGINES` | `qwen3,kokoro,edge` | Engines loaded at startup; others load on first request |
| `MAX_ACTIVE_WORKERS` | `1` | GPU worker engines kept loaded at once (LRU eviction) |
| `WORKER_IDLE_SECONDS` | `900` | Stop a worker after this much idle time (0 = never) |
| `WORKER_START_TIMEOUT` | `1800` | Seconds to wait for a worker's first start (includes weight download) |
| `CHATTERBOX_VARIANT` | `multilingual` | `multilingual`, `english` or `turbo` (turbo needs a reference voice) |
| `PIPER_DEFAULT_VOICE` | `en_US-lessac-medium` | |
| `INDEXTTS_MODEL` / `COSYVOICE_MODEL` / `BREEZYVOICE_MODEL` / `F5_MODEL` | see workers | Override checkpoints |

`/health`, the `/ui` page itself and `/files/<random-id>` stay unauthenticated. File names are random UUIDs.
