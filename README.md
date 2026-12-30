<p align="center"><img src="docs/banner.svg" alt="chorus-tts: many text-to-speech engines, one local server" width="100%"></p>

# chorus-tts

**Many text-to-speech engines, one local server, no Python setup.**

Running modern TTS models yourself usually means hours of fighting Python versions, virtual environments, CUDA and torch versions that conflict between engines. That's especially painful on Windows. chorus-tts packages nine engines into one ready-made Docker image for NVIDIA GPUs. You pull it, start it and open a web page.

* **Nine engines:** Qwen3-TTS, Kokoro, Edge TTS, Chatterbox, IndexTTS-2, CosyVoice 3, F5-TTS, BreezyVoice and Piper.
* **Voice cloning** from a 3–10 second clip of anyone speaking (with their permission).
* **A web UI** to install engines, try voices and clone voices, with no command line needed.
* **Works with your apps:** an OpenAI-compatible API (a drop-in for the OpenAI SDK) and an MCP server for AI assistants such as Claude, Cursor and VS Code.
* **Runs locally.** Your text stays on your machine, except with Edge TTS, which is a Microsoft cloud service.

## Contents

* [What you need](#what-you-need)
* [Quick start](#quick-start)
* [Using the web UI](#using-the-web-ui)
* [Engines](#engines)
* [Use it from your code](#use-it-from-your-code)
* [Use it from AI assistants (MCP)](#use-it-from-ai-assistants-mcp)
* [Configuration](#configuration)
* [Licenses](#licenses)
* [Update, uninstall, troubleshoot](#update)

## What you need

* An **NVIDIA GPU** with about **10 GB of VRAM** for the default engines (16 GB is comfortable). Using `QWEN_MODEL_SIZE=0.6B` lowers this; see [Configuration](#configuration).
* About **25 GB of free disk**: 9–13 GB for the image (a 4.5 GB download) and about 10 GB of model weights on first start. Each add-on engine you install takes another 0.2–8 GB.
* **Docker with GPU support:**

### Windows 10/11

1. Install the latest **NVIDIA driver** for your GPU from [nvidia.com/drivers](https://www.nvidia.com/drivers). Install it on Windows only; WSL needs no separate driver.
2. Install **WSL 2**: open PowerShell as Administrator, run `wsl --install`, then restart.
3. Install **[Docker Desktop](https://www.docker.com/products/docker-desktop/)** and keep the default *Use the WSL 2 based engine* setting. GPU support is built in, so you don't need the NVIDIA Container Toolkit on Windows.

### Linux

Install the NVIDIA driver, [Docker Engine](https://docs.docker.com/engine/install/) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Then run `sudo nvidia-ctk runtime configure --runtime=docker` and restart Docker.

### Check that Docker sees your GPU

```powershell
docker run --rm --gpus all ubuntu nvidia-smi
```

If you see a table with your GPU's name, you're ready. If not, see [Troubleshooting](#troubleshooting).

## Quick start

You don't need to clone this repository or install Python. The image is public on GitHub Container Registry, so no login is needed either.

### Option A: Docker Compose (recommended)

Make a folder and download the compose file into it.

PowerShell:

```powershell
mkdir chorus-tts; cd chorus-tts
```
```powershell
Invoke-WebRequest https://raw.githubusercontent.com/MyNewWish/chorus-tts/main/docker-compose.yml -OutFile docker-compose.yml
```

bash:

```bash
mkdir chorus-tts && cd chorus-tts && curl -fsSLO https://raw.githubusercontent.com/MyNewWish/chorus-tts/main/docker-compose.yml
```

Start it:

```powershell
docker compose up -d
```

### Option B: one `docker run` command

```powershell
docker run -d --name chorus-tts --gpus all -p 8555:8000 -e PUBLIC_BASE_URL=http://localhost:8555 -v chorus-tts-data:/data --restart unless-stopped ghcr.io/mynewwish/chorus-tts:latest
```

### Then

1. **Wait for the first start.** It downloads about 10 GB of model weights, which can take a while. Follow the progress with `docker logs -f chorus-tts`. The server is ready when **http://localhost:8555/health** shows `"status":"ok"` and `docker ps` lists `chorus-tts` as `(healthy)`.
2. **Open http://localhost:8555/ui** in your browser and try a voice in the **Playground** tab.

The server starts again by itself after a reboot. Weights, saved voices and installed engines live in a Docker volume, so they survive updates. Compose names it after your folder (`chorus-tts_chorus-tts-data`); Option B names it `chorus-tts-data`. Because they're two separate volumes, switching between options downloads everything again.

> **Offline or air-gapped machine?** Use the `:full` image instead. It has every add-on engine built in (about 45 GB). With Compose, put `CHORUS_IMAGE=ghcr.io/mynewwish/chorus-tts:full` in a `.env` file next to `docker-compose.yml`. With `docker run`, replace `:latest` with `:full`.

## Using the web UI

Open **http://localhost:8555/ui**. The tabs are:

* **Engines:** every engine with its status, size and license.
  * **Install** sets up an add-on engine and downloads its model, with a live log. If its license needs acceptance, you're asked first (see [Licenses](#licenses)). No Hugging Face account is needed. If a download is interrupted, the button becomes **Repair**.
  * **Test** loads the engine, speaks a sample sentence and lets you play it back.
  * **Enabled / Disabled** shows or hides an engine in the API and MCP right away. Its files stay on disk.
  * **Uninstall** deletes an add-on and its model to free disk space. Your cloned voices are kept.
* **Playground:** pick any installed engine and type text. You can choose a voice, style instructions and speed, or upload a reference clip to clone a voice.
* **Connect:** ready-to-paste setup for Claude Code, Claude Desktop, Cursor, VS Code and curl, with a **Test connection** button.

## Engines

Qwen3-TTS, Kokoro and Edge TTS are built in and work right away. The other six are **add-ons**: install the ones you want from the **Engines** tab in `/ui`. They're separate because each needs its own incompatible set of Python packages; chorus-tts keeps them apart so you don't have to.

| Engine | `model` name | Clones voices | Good for |
|---|---|---|---|
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 1.7B/0.6B | `qwen3-tts` | ✅ | 10 languages, 9 built-in speakers, style control with `instructions` ("very excited, slightly fast") |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | `kokoro` | ❌ | Very fast; about 50 voices (en/es/fr/hi/it/ja/pt/zh) |
| [Edge TTS](https://github.com/rany2/edge-tts) | `edge-tts` | ❌ | 300+ Microsoft neural voices; needs internet |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) (add-on) | `chatterbox` | ✅ | 23 languages; emotion control (`exaggeration`, `cfg_weight`). The upstream project was archived in Aug 2026 |
| [IndexTTS-2](https://github.com/index-tts/index-tts) (add-on) | `indextts2` | ✅ | Chinese and English; emotion from `instructions` or `emo_vector` |
| [CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice) (add-on) | `cosyvoice3` | ✅ | Many languages plus Chinese dialects (e.g. `instructions: "请用广东话表达"`) |
| [F5-TTS](https://github.com/SWivid/F5-TTS) (add-on) | `f5-tts` | ✅ | English and Chinese |
| [BreezyVoice](https://huggingface.co/MediaTek-Research/BreezyVoice-300M) (add-on) | `breezyvoice` | ✅ | Taiwanese Mandarin; pronunciation fixes like `好[:ㄏㄠ3]` |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) (add-on) | `piper` | ❌ | Hundreds of light voices on the CPU (`en_US-lessac-medium` …) |

Choosing an engine:

* The OpenAI names `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` use Qwen3 (change it with `DEFAULT_ENGINE`).
* The voice name can also pick the engine: `zh-CN-XiaoxiaoNeural`-style → Edge, `af_heart`-style → Kokoro, `en_US-lessac-medium`-style → Piper, and a saved cloned voice → Qwen3.
* A saved cloned voice works with any engine that can clone: `{"model": "chatterbox", "voice": "alice"}`.
* Engine-specific settings go in `options`, for example `{"options": {"exaggeration": 0.7}}` for Chatterbox, `{"nfe_step": 32}` for F5, `{"speaker_id": 3}` for Piper, or `{"seed": 42}` for any cloning add-on.

The first request to an add-on starts it, which can take a minute or more. To fit a 16 GB GPU, only one add-on stays loaded at a time by default, and an idle add-on is stopped after 15 minutes. See `MAX_ACTIVE_WORKERS` and `WORKER_IDLE_SECONDS` under [Configuration](#configuration).

## Use it from your code

The API copies OpenAI's text-to-speech API, so the official OpenAI SDK works by changing the base URL:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8555/v1", api_key="unused")

client.audio.speech.create(model="tts-1", voice="Ryan", input="Hello there!").write_to_file("a.mp3")
client.audio.speech.create(model="kokoro", voice="af_heart", input="Fast and light.").write_to_file("b.mp3")
client.audio.speech.create(model="edge-tts", voice="zh-CN-XiaoxiaoNeural", input="你好").write_to_file("c.mp3")
# Style control (Qwen3); the same field as gpt-4o-mini-tts
client.audio.speech.create(model="qwen3-tts", voice="Vivian", input="I can't believe it!",
                           instructions="very excited, slightly fast").write_to_file("d.mp3")
```

Request fields: `model`, `input`, `voice`, `response_format` (`mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`), `speed` (0.25–4) and `instructions`. Extra fields: `language`, `reference_audio` (base64, data URI or URL), `reference_text` and `voice_design`.

The full interactive API reference is at **http://localhost:8555/docs**.

The `curl` examples below are written for bash. On Windows, run them in Git Bash or WSL, or use the **Playground** tab and `/docs` instead.

### Clone a voice

```bash
# One-off: upload a clip and get speech back
curl -X POST localhost:8555/v1/audio/speech/clone \
  -F input="This is my cloned voice." -F reference_audio=@me.wav \
  -F reference_text="Exact words spoken in me.wav" -o out.mp3

# Save a voice once, then use it by name like any other voice
curl -X POST localhost:8555/v1/audio/voices -F name=alice -F audio=@alice.wav \
  -F reference_text="Exact words spoken in alice.wav" -F language=en
curl localhost:8555/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model":"tts-1","voice":"alice","input":"Hi, I am Alice."}' -o alice.mp3
```

**Tip:** include `reference_text`, the exact words spoken in the clip. It makes clones clearly better.
List saved voices with `GET /v1/audio/voices` and delete one with `DELETE /v1/audio/voices/{name}`.

### Many lines at once (batch)

```bash
curl localhost:8555/v1/audio/speech/batch -H 'content-type: application/json' -d '{
  "output": "json",
  "items": [
    {"id": "1", "input": "First line",  "voice": "Ryan"},
    {"id": "2", "input": "Second line", "voice": "Vivian", "language": "en"},
    {"id": "3", "input": "Third line",  "voice": "alice"}
  ]}'
```

* `"output": "json"` returns base64 audio per item; `"output": "zip"` returns an archive with a `manifest.json`.
* A failed item doesn't fail the whole batch.
* **One engine per batch:** every item must use the same engine; a mixed batch is rejected. Send one batch per engine instead.
* Qwen3 processes batch items together on the GPU, so a batch is much faster than separate requests.

### List models, languages and voices

```bash
curl localhost:8555/v1/models                                        # every model with its languages, license and features
curl localhost:8555/v1/audio/languages                               # language code -> models that support it
curl "localhost:8555/v1/audio/voices?engine=kokoro&language=en-GB"   # voices, filtered by engine and/or language
curl "localhost:8555/v1/audio/voices?engine=clone"                   # your saved cloned voices
```

## Use it from AI assistants (MCP)

chorus-tts is also an MCP server, so assistants such as Claude, Cursor and VS Code can speak, clone voices and list voices themselves.

The easiest way to set it up is the **Connect** tab in `/ui`, which gives copy-paste setup for each client. For Claude Code:

```powershell
claude mcp add --transport http chorus-tts http://localhost:8555/mcp
```

Generic client config:

```json
{ "mcpServers": { "chorus-tts": { "type": "http", "url": "http://localhost:8555/mcp" } } }
```

If you set an `API_KEY`, add `"headers": { "Authorization": "Bearer <API_KEY>" }`.

* The endpoint is `http://<host>:8555/mcp` (Streamable HTTP only; there is no stdio transport).
* The tools are `text_to_speech`, `clone_voice_speech`, `design_voice_speech`, `batch_text_to_speech`, `list_models`, `list_voices`, `register_voice` and `delete_voice`.
* Results include a download link to the audio and, unless `include_audio=false`, the audio itself. If clients reach the server by another address than `localhost:8555`, set `PUBLIC_BASE_URL` to that address so the links work.

## Configuration

Nothing needs configuring. To change a setting with Compose, create a file named `.env` next to `docker-compose.yml`, for example:

```ini
CHORUS_PORT=9000
QWEN_MODEL_SIZE=0.6B
API_KEY=choose-a-long-secret
```

Then run `docker compose up -d` again. With `docker run`, pass each setting as `-e NAME=value` instead.

**Sharing the server on a network?** Set `API_KEY`. Clients must then send `Authorization: Bearer <key>` (or `X-API-Key`). The `/ui` page asks for the key once and remembers it in your browser. These stay open without the key: `/health`, the `/ui` page itself, the API docs (`/docs`, `/redoc`, `/openapi.json`) and generated audio links (random, unguessable names).

### Settings you can put in `.env`

| Setting | Default | What it does |
|---|---|---|
| `CHORUS_PORT` | `8555` | Port on your machine (Compose only) |
| `CHORUS_IMAGE` | `ghcr.io/mynewwish/chorus-tts:latest` | Image to run; `...:full` for offline use (Compose only) |
| `API_KEY` | – | Require this key on the API, `/admin` and MCP |
| `PUBLIC_BASE_URL` | `http://localhost:<port>` with Compose; none otherwise (links are then relative) | Address clients use to reach the server (for audio links) |
| `DEFAULT_ENGINE` | `qwen3` | Engine used for `tts-1` and other OpenAI model names |
| `ENGINES` | all nine | Engines that may be used. `/ui` can switch these on and off, but not add others |
| `QWEN_MODEL_SIZE` | `1.7B` | `1.7B` or `0.6B` (less VRAM, slightly lower quality) |
| `QWEN_ENABLE_DESIGN` | `false` | Also load Qwen3 VoiceDesign (describe a new voice in words) |
| `PRELOAD_ENGINES` | `qwen3,kokoro,edge` | Engines loaded at startup; the rest load on first use |
| `MAX_ACTIVE_WORKERS` | `1` | Add-on engines kept loaded at once; raise it on 24 GB+ GPUs |
| `WORKER_IDLE_SECONDS` | `900` | Stop an idle add-on after this many seconds (0 = never) |
| `ACCEPT_LICENSES` | – | Accept engine licenses without the UI, e.g. `f5,indextts2,piper` or `all` |
| `ADMIN_ENABLED` | `true` | `false` disables installs and downloads (`/ui` becomes read-only) |
| `MAX_BATCH_SIZE` | `8` | Max lines Qwen3 processes together on the GPU |
| `BATCH_WAIT_MS` | `30` | How long Qwen3 waits to group requests together |
| `HF_DOWNLOAD_WORKERS` | `8` | Files downloaded in parallel per model |
| `HF_XET_HIGH_PERFORMANCE` | `1` | Faster downloads of large files (more CPU and RAM); `0` to turn off |

### Advanced settings

The compose file doesn't pass these through, so they have no effect in `.env`. Set them with `docker run -e NAME=value`, or add them under `environment:` in your `docker-compose.yml`.

| Setting | Default | What it does |
|---|---|---|
| `QWEN_DEFAULT_SPEAKER` | `Ryan` | Default Qwen3 voice |
| `QWEN_ATTN` | `sdpa` | Attention implementation; `flash_attention_2` needs flash-attn installed |
| `WORKER_START_TIMEOUT` | `1800` | Seconds to wait for an add-on's first start (includes downloading) |
| `MAX_CHUNK_CHARS` | `300` | Long text is split at sentence boundaries into chunks of this size |
| `MAX_BATCH_ITEMS` | `64` | Max items in one batch request |
| `OUTPUT_TTL_SECONDS` | `86400` | How long generated audio files are kept |
| `CHATTERBOX_VARIANT` | `multilingual` | `multilingual`, `english` or `turbo` (turbo needs a reference voice) |
| `PIPER_DEFAULT_VOICE` | `en_US-lessac-medium` | Default Piper voice |
| `INDEXTTS_MODEL` / `COSYVOICE_MODEL` / `BREEZYVOICE_MODEL` / `F5_MODEL` | built-in | Use a different checkpoint |

## Licenses

chorus-tts itself is released under the [MIT License](LICENSE). That covers this project's own code only. **Each engine and its model weights have their own license**, and some don't allow commercial use:

| Engine | License | Acceptance in `/ui` |
|---|---|---|
| Qwen3-TTS, Kokoro, CosyVoice 3, BreezyVoice | Apache-2.0 | – |
| Chatterbox | MIT. Every output carries an imperceptible Perth watermark | notice only |
| Edge TTS | Microsoft online service: your text is sent to Microsoft | notice only |
| F5-TTS | Code MIT; **pretrained weights CC-BY-NC-4.0** (non-commercial) | required |
| IndexTTS-2 | bilibili Model Use License (separate license above 100M monthly active users), and it loads the Amphion **MaskGCT** codec, which is **CC-BY-NC-4.0** | required |
| Piper | **GPL-3.0** engine; each voice has its own dataset license | required |

Check these before any commercial use. Only clone voices of people who have agreed to it.

## Update

With Compose, from your `chorus-tts` folder:

```powershell
docker compose pull
```
```powershell
docker compose up -d
```

With `docker run`: run `docker pull ghcr.io/mynewwish/chorus-tts:latest` and `docker rm -f chorus-tts`, then the same `docker run` command as before.

Your weights, voices and installed engines are kept.

## Uninstall

* **Stop and remove the server, keeping the downloaded data:** `docker compose down` (or `docker rm -f chorus-tts`).
* **Also delete all weights, voices and installed engines:** `docker compose down -v` (with `docker run`: `docker volume rm chorus-tts-data` after removing the container). This frees the most disk and can't be undone.
* **Remove the image:** `docker rmi ghcr.io/mynewwish/chorus-tts:latest`.

## Troubleshooting

To see what the server is doing, run `docker logs -f chorus-tts`.

| Problem | Fix |
|---|---|
| `could not select device driver "nvidia"` or no GPU in `nvidia-smi` | **Windows:** update the NVIDIA driver, run `wsl --update`, then restart Docker Desktop. **Linux:** install the NVIDIA Container Toolkit, run `sudo nvidia-ctk runtime configure --runtime=docker` and restart Docker. |
| `/health` isn't ready for a long time | The first start downloads about 10 GB. Watch `docker logs -f chorus-tts`. |
| `port is already allocated` | Something else uses port 8555. Set `CHORUS_PORT=9000` in `.env` (or use `-p 9000:8000` with `docker run`). |
| An engine returns "not installed" or "disabled", or is missing from the model list | Install or enable it in the **Engines** tab in `/ui`. |
| Out of GPU memory | Set `QWEN_MODEL_SIZE=0.6B` and keep `MAX_ACTIVE_WORKERS=1`. If you don't use Kokoro, remove it from `PRELOAD_ENGINES` so it loads only when needed. |
| Audio links from MCP don't open | Set `PUBLIC_BASE_URL` to the address your client uses to reach the server. |

## Building from source

Want to build the image yourself, change the code or publish a release? See [DEVELOPMENT.md](DEVELOPMENT.md).
