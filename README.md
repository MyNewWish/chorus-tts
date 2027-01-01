<p align="center"><img src="docs/banner.svg" alt="chorus-tts: many text-to-speech engines, one local server" width="100%"></p>

# chorus-tts

**Many text-to-speech engines, one local server, no Python setup.**

Running modern TTS models yourself usually means hours of fighting Python versions, virtual environments, CUDA and torch versions that conflict between engines. That's especially painful on Windows. chorus-tts is one small Docker image for NVIDIA GPUs. You pull it, start it, open a web page and click **Install** on the engines you want.

* **Nine engines:** Qwen3-TTS, Kokoro, Edge TTS, Chatterbox, IndexTTS-2, CosyVoice 3, F5-TTS, BreezyVoice and Piper.
* **Speech to text and subtitles** for audio and video files, in up to 100 languages, with Qwen3-ASR, Whisper, Parakeet and others, on the GPU or the CPU.
* **Sound effects** from a text description, with Stable Audio 3 Small-SFX and Stable Audio Open 1.0.
* **Shares your GPU:** models take turns, and leave the GPU as soon as they have nothing to do.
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

* An **NVIDIA GPU**. Only one model is on the GPU at a time: Kokoro needs about 0.5 GB, Qwen3-TTS about 4 GB and IndexTTS-2, the largest, about 7 GB, plus 1–2 GB to work in.
* **Free disk:** about 1.5 GB for the image (a 0.4 GB download), then 0.2–16 GB per engine. Kokoro takes about 7.5 GB and Qwen3-TTS about 16 GB; together they take about 17 GB, because they share their program files.
* **System memory:** idle models wait in RAM for 15 minutes so that the next request is fast. 16 GB works; 32 GB lets several models wait at once.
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

1. **Open http://localhost:8555/ui** in your browser. The server starts within seconds.
2. **Install a voice engine.** The page suggests two: **Kokoro** (small and very fast) and **Qwen3-TTS** (clones voices and follows style instructions). This downloads several GB, with a live log.
3. Try a voice in the **Playground** tab.

The server starts again by itself after a reboot. Weights, saved voices and installed engines live in a Docker volume, so they survive updates. Compose names it after your folder (`chorus-tts_chorus-tts-data`); Option B names it `chorus-tts-data`. Because they're two separate volumes, switching between options downloads everything again.

> **Want every engine's program files in the image?** Use the `:full` image instead (about 50 GB). Models are still downloaded when you click Install, so an offline machine needs a data volume that already has them. With Compose, put `CHORUS_IMAGE=ghcr.io/mynewwish/chorus-tts:full` in a `.env` file next to `docker-compose.yml`. With `docker run`, replace `:latest` with `:full`.

## Using the web UI

Open **http://localhost:8555/ui**. The tabs are:

* **Engines:** every engine with its status, model size and license. The buttons at the top filter by type, such as voice, speech to text or sound effects. **yt-dlp** below them is an optional add-on that turns links into text and downloads videos (see [Speech to text](#speech-to-text)).
  * **Install** sets up an engine and downloads its model, with a live log. If its license needs acceptance, you're asked first (see [Licenses](#licenses)). Only the two Stable Audio models need a free Hugging Face account; the page walks you through it (see [Sound effects](#sound-effects)). If a download is interrupted, the button becomes **Repair**. **Cancel** stops a running install or test.
  * **Test** loads the engine, generates a sample and lets you play it back.
  * **Enabled / Disabled** shows or hides an engine in the API and MCP right away. Its files stay on disk.
  * **Uninstall** deletes an engine and its model to free disk space. Your cloned voices are kept.
* **Playground:** pick any installed engine. Voices: type text, choose a voice, style instructions and speed, or upload a reference clip to clone a voice. Sound effects: describe the sound. Speech to text: upload a file, record with your microphone or paste a link, and get text or subtitles. Browsers allow the microphone only on `localhost` or `https` pages.
* **History:** what was created in the last day, over MCP, the API or the Playground: when, with which engine, its text or transcript, and the error if it failed. Play, download or delete each file, or delete everything at once. It shows 50 entries per page. The line at the top sums up the files on the server. Files and history are deleted by themselves after a day. Everyone who can open `/ui` can read these texts, so set `API_KEY` on a shared server, or `HISTORY=false` to keep no list.
* **Installs & tests:** past installs, updates, uninstalls and tests with their logs. The list starts empty after a restart.
* **Connect:** ready-to-paste setup for Claude Code, Claude Desktop, Cursor, VS Code and curl, with a **Test connection** button.

## Engines

Install the ones you want from the **Engines** tab in `/ui`. Only Edge TTS works without installing anything, because it's an online service. Engines are separate because most need their own incompatible set of Python packages; chorus-tts keeps them apart so you don't have to.

| Engine | `model` name | Clones voices | Good for |
|---|---|---|---|
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 1.7B/0.6B | `qwen3-tts` | ✅ | 10 languages, 9 built-in speakers, style control with `instructions` ("very excited, slightly fast") |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | `kokoro` | ❌ | Very fast; about 50 voices (en/es/fr/hi/it/ja/pt/zh) |
| [Edge TTS](https://github.com/rany2/edge-tts) | `edge-tts` | ❌ | 300+ Microsoft neural voices; needs internet |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) | `chatterbox` | ✅ | 23 languages; emotion control (`exaggeration`, `cfg_weight`). The upstream project was archived in Aug 2026 |
| [IndexTTS-2](https://github.com/index-tts/index-tts) | `indextts2` | ✅ | Chinese and English; emotion from `instructions` or `emo_vector` |
| [CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice) | `cosyvoice3` | ✅ | Many languages plus Chinese dialects (e.g. `instructions: "请用广东话表达"`) |
| [F5-TTS](https://github.com/SWivid/F5-TTS) | `f5-tts` | ✅ | English and Chinese |
| [BreezyVoice](https://huggingface.co/MediaTek-Research/BreezyVoice-300M) | `breezyvoice` | ✅ | Taiwanese Mandarin; pronunciation fixes like `好[:ㄏㄠ3]` |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) | `piper` | ❌ | Hundreds of light voices on the CPU (`en_US-lessac-medium` …) |
| [Stable Audio 3 Small-SFX](https://huggingface.co/stabilityai/stable-audio-3-small-sfx) | `stable-audio-3-sfx` | – | Sound effects up to 120 s, stereo |
| [Stable Audio Open 1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0) | `stable-audio-open` | – | Sound effects and short music loops up to 47 s, stereo; slower |
| Speech to text | [8 models](#speech-to-text) | – | Recordings of any length, subtitles; on the GPU or the CPU |

Choosing an engine:

* The OpenAI names `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` use Qwen3 (change it with `DEFAULT_ENGINE`), or Kokoro when Qwen3 is not installed. They never switch to Edge TTS by themselves, because it sends your text to Microsoft.
* The voice name can also pick the engine: `zh-CN-XiaoxiaoNeural`-style → Edge, `af_heart`-style → Kokoro, `en_US-lessac-medium`-style → Piper, and a saved cloned voice → Qwen3.
* A saved cloned voice works with any engine that can clone: `{"model": "chatterbox", "voice": "alice"}`.
* Engine-specific settings go in `options`, for example `{"options": {"exaggeration": 0.7}}` for Chatterbox, `{"nfe_step": 32}` for F5, `{"speaker_id": 3}` for Piper, or `{"seed": 42}` for any cloning engine except Qwen3.

### How engines share the GPU

* **One model at a time.** Requests for different models wait in a queue instead of overloading the GPU. Requests for the model that is already loaded go first, for up to 30 seconds.
* **The GPU is freed right away.** When no request is waiting, the model moves to system memory within a few seconds, so games or other AI tools can use the GPU. It keeps about 0.35 GB there until it stops, after 15 idle minutes.
* **The next request is fast.** Coming back from system memory takes about a second. Only the first request after a stop loads from disk, which takes 15–60 seconds.
* **If the GPU is full or the queue is too long,** the request fails with HTTP 503 and a clear message, so you can try again.

Have a GPU just for this? Set `GPU_IDLE_SECONDS=-1` to keep the last model on it, and raise `MAX_ACTIVE_WORKERS` on 24 GB+ cards. See [Configuration](#configuration).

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

If you save a voice without it and a speech-to-text engine is installed, the server transcribes the clip for you. The response then has `"ref_text_auto": true` and the text in `ref_text`. If a word is wrong, save the voice again with the right `reference_text` and `overwrite=true`.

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
* **Items may use different models.** They are grouped so that each model loads only once, and the results come back in your order.
* Qwen3 processes batch items together on the GPU, so a batch is much faster than separate requests.

### Sound effects

The two Stable Audio models turn a description into a stereo sound. Install one in `/ui` first. Stability AI only lets signed-in Hugging Face users download them, so the install dialog asks you to:

1. Open the model page and accept the terms, with a free Hugging Face account.
2. Create a **read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and paste it into the dialog. It's stored in the data volume and never shown again. A token set there is used instead of `HF_TOKEN` from `.env`; remove it to go back to that one.

```bash
curl localhost:8555/v1/audio/sound-effects -H 'content-type: application/json' \
  -d '{"prompt":"heavy rain on a tin roof with distant thunder","duration":10}' -o rain.mp3

# Several at once; each item has its own length and seed
curl localhost:8555/v1/audio/sound-effects/batch -H 'content-type: application/json' -d '{
  "output": "zip",
  "items": [
    {"id": "door", "prompt": "a wooden door creaks open", "duration": 4},
    {"id": "glass", "prompt": "glass shattering on a stone floor", "duration": 3, "seed": 7}
  ]}' -o sounds.zip
```

Fields: `prompt`, `model` (default `stable-audio-3-sfx`), `duration` in seconds (at least 1, default 5), `seed`, `negative_prompt` (what to avoid), `response_format` (`mp3`, `opus`, `aac`, `flac`, `wav`) and `options` (`steps`, `cfg_scale`). The seed that was used is in the `X-Seed` header, or in each batch result.

### Speech to text

Install one or more of these in `/ui` first:

| Engine | `model` name | Runs on | Languages | Download* | 64-minute lecture** |
|---|---|---|---|---|---|
| [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | `qwen3-asr` | GPU, 5 GB | 30 | 6.5 GB | 6.3 min, 6.2% |
| [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | `qwen3-asr-0.6b` | GPU, 2.5 GB | 30 | 3.7 GB | 6.0 min, 8.1% |
| [Whisper turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | `whisper-turbo` | GPU, 2.5 GB | 100 | 1.6 GB | 1.0 min, 3.7% |
| [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) | `whisper-large-v3` | GPU, 4 GB | 100 | 3.1 GB | 3.0 min, 4.9% |
| [Whisper small](https://huggingface.co/openai/whisper-small) | `whisper-small` | CPU | 99 | 0.5 GB | not measured |
| [Parakeet v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | `parakeet` | CPU | 25 European | 0.7 GB | 1.8 min, 8.4% |
| [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | `cohere-nano` | CPU | 14 | 0.5 GB | 3.2 min, 8.2% |
| [SenseVoice Small](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) | `sensevoice` | CPU | Chinese, Cantonese, English, Japanese, Korean | 0.25 GB | 1.3 min, 6.9% |

\* The model alone. \** Time, and the share of words that differ from the human-made captions. Measured on an RTX 4080 SUPER, and with `ASR_CPU_THREADS=4` on the CPU (those models alone, outside the server). One English lecture is a rough guide, not a ranking.

* **Qwen3-ASR 1.7B** is the default. On short recordings of native speakers it made slightly fewer mistakes than Whisper turbo in six of seven languages (Arabic, Chinese, English, German, Korean, Vietnamese; not Japanese).
* **Whisper turbo** is about six times as fast, and knows the most languages. It may write Chinese in Traditional characters.
* **The CPU engines** never wait for the GPU. Parakeet and Cohere Nano do not report which language they heard.

Then send an audio or video file; any format ffmpeg reads works, such as mp3, m4a, wav or mp4.

```bash
curl localhost:8555/v1/audio/transcriptions -F file=@meeting.mp3
# {"text": "...", "language": "en", "duration": 42.1, "model": "qwen3-asr"}

curl localhost:8555/v1/audio/transcriptions -F file=@clip.mp4 -F language=ja -F response_format=text
```

It works with the OpenAI client library too:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8555/v1", api_key="none")
print(client.audio.transcriptions.create(model="whisper-1", file=open("meeting.mp3", "rb")).text)
```

Fields: `file` or `url`, `model`, `language` (detected when left out) and `response_format`. Without a `model`, the server uses `qwen3-asr`, or another installed engine when that one is missing. So do `whisper-1` and OpenAI's other transcription model names; for real Whisper ask for `whisper-turbo`.

**Subtitles:** set `response_format` to `srt` or `vtt`:

```bash
curl localhost:8555/v1/audio/transcriptions -F file=@talk.mp4 -F response_format=srt -o talk.srt
```

`verbose_json` returns the same pieces as `segments` with `start` and `end` in seconds; add `-F "timestamp_granularities[]=word"` for the time of every word. It follows OpenAI's format, but `language` is a code such as `en`, and fields about the model's inner workings are left out. Qwen3-ASR has timestamps for 11 of its languages (Chinese, Cantonese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian, Spanish); the other engines have them for all of theirs.

**Long recordings** are cut at pauses, transcribed in pieces (up to 3 minutes, or 30 seconds with some engines) and returned as one text. Other engines get their turn in between. The answer comes when everything is done, so give your client a long timeout (the OpenAI client stops after 10 minutes by default). Closing the connection stops the work; a cancel message sent over MCP does not. The limits are 4 hours and 2 GB; change them with `ASR_MAX_MINUTES` and `ASR_MAX_UPLOAD_MB`.

**From a link:** click **Install** under **yt-dlp** on the Engines tab of `/ui` (about 45 MB). [yt-dlp](https://github.com/yt-dlp/yt-dlp) knows YouTube and many other sites. Then paste a link on the same card, or try the test link, and choose **Get text** or **Download video**. The switch on the card turns links off without uninstalling anything. Over the API, send `url` instead of `file`:

```bash
curl localhost:8555/v1/audio/transcriptions -F url="https://www.youtube.com/watch?v=jNQXAC9IVRw"
```

To download the video instead (up to 1080p, as mp4 where possible):

```bash
curl localhost:8555/v1/video/downloads -F url="https://www.youtube.com/watch?v=jNQXAC9IVRw"
```

The answer has the `url` of the file, its `title`, `duration` and `bytes`. The file is deleted after a day (`OUTPUT_TTL_SECONDS`). Until then, `/v1/audio/transcriptions` also takes this link as `url`, like that of any file the server made.

One video or episode at a time: no playlists, livestreams, or videos that need a login. The length and size limits above apply. Links to local or private network addresses are refused. Sites change often; if one stops working, click **Update**. Only download what you are allowed to.

### List models, languages and voices

```bash
curl localhost:8555/v1/models                                        # every model with its languages, license and features
curl localhost:8555/v1/audio/languages                               # language code -> models that can speak it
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
* The tools are `text_to_speech`, `clone_voice_speech`, `design_voice_speech`, `batch_text_to_speech`, `generate_sound_effect`, `batch_generate_sound_effects`, `transcribe`, `download_video`, `list_models`, `list_voices`, `register_voice` and `delete_voice`. The two sound tools appear once a sound model is installed, and `transcribe` once a speech-to-text model is. `transcribe` takes a link to the file itself, or the file as base64 up to about 40 MB; with the yt-dlp add-on, `url` takes the link of a video or podcast episode. `response_format` `srt` or `vtt` returns subtitles.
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
| `ENGINES` | all | Engines that may be used. `/ui` can switch these on and off, but not add others |
| `QWEN_MODEL_SIZE` | `1.7B` | `1.7B` or `0.6B` (less VRAM, slightly lower quality) |
| `QWEN_ENABLE_DESIGN` | `false` | Also allow Qwen3 VoiceDesign (describe a new voice in words) |
| `PRELOAD_ENGINES` | – | Engines to load into system memory at startup and keep there; the rest load on first use |
| `MAX_ACTIVE_WORKERS` | `1` | Engines on the GPU at once; raise it on 24 GB+ GPUs |
| `GPU_IDLE_SECONDS` | `0` | How long an idle engine keeps the GPU before it moves to system memory. `-1`: until another engine needs the room |
| `GPU_WAIT_SECONDS` | `60` | How long a request waits for other programs to free the GPU |
| `WORKER_IDLE_SECONDS` | `900` | Stop an idle engine after this many seconds, freeing its system memory (0 = never) |
| `MAX_QUEUE` | `100` | Requests that may wait at once; more get HTTP 503 |
| `HF_TOKEN` | – | Hugging Face read token for the Stable Audio models; a token entered in `/ui` is used instead |
| `ACCEPT_LICENSES` | – | Accept engine licenses without the UI, e.g. `f5,indextts2,piper` or `all` |
| `ADMIN_ENABLED` | `true` | `false` disables installs and downloads (`/ui` becomes read-only) |
| `MAX_BATCH_SIZE` | `8` | Max lines Qwen3 processes together on the GPU |
| `BATCH_WAIT_MS` | `30` | How long Qwen3 waits to group requests together |
| `ASR_MAX_MINUTES` | `240` | Longest recording that can be transcribed |
| `ASR_MAX_UPLOAD_MB` | `2048` | Largest file that can be transcribed |
| `ASR_CPU_THREADS` | `4` | CPU cores a speech-to-text engine on the CPU may use |
| `HF_DOWNLOAD_WORKERS` | `8` | Files downloaded in parallel per model |
| `HF_XET_HIGH_PERFORMANCE` | `1` | Faster downloads of large files (more CPU and RAM); `0` to turn off |

### Advanced settings

The compose file doesn't pass these through, so they have no effect in `.env`. Set them with `docker run -e NAME=value`, or add them under `environment:` in your `docker-compose.yml`.

| Setting | Default | What it does |
|---|---|---|
| `QWEN_DEFAULT_SPEAKER` | `Ryan` | Default Qwen3 voice |
| `QWEN_ATTN` | `sdpa` | Attention implementation; `flash_attention_2` needs flash-attn installed |
| `WORKER_START_TIMEOUT` | `1800` | Seconds to wait for an engine's first start (includes downloading) |
| `MAX_CHUNK_CHARS` | `300` | Long text is split at sentence boundaries into chunks of this size |
| `MAX_BATCH_ITEMS` | `64` | Max items in one batch request |
| `OUTPUT_TTL_SECONDS` | `86400` | How long generated files and the history are kept |
| `HISTORY` | `true` | `false` keeps no list of what was created, and deletes the existing one |
| `CHATTERBOX_VARIANT` | `multilingual` | `multilingual`, `english` or `turbo` (turbo needs a reference voice) |
| `PIPER_DEFAULT_VOICE` | `en_US-lessac-medium` | Default Piper voice |
| `INDEXTTS_MODEL` / `COSYVOICE_MODEL` / `BREEZYVOICE_MODEL` / `F5_MODEL` | built-in | Use a different checkpoint |

## Licenses

chorus-tts itself is released under the [MIT License](LICENSE). That covers this project's own code only. **Each engine and its model weights have their own license**, and some don't allow commercial use:

| Engine | License | Acceptance in `/ui` |
|---|---|---|
| Qwen3-TTS, Qwen3-ASR, Kokoro, CosyVoice 3, BreezyVoice | Apache-2.0 | – |
| Whisper (turbo, large-v3, small), faster-whisper | MIT | – |
| Cohere Transcribe 2 Nano | Apache-2.0 | – |
| Parakeet TDT 0.6B v3 | **CC-BY-4.0** by NVIDIA: name the source when you pass it on. Converted to ONNX by istupakov | – |
| SenseVoice Small | **FunASR Model License** by Alibaba: free to use and share when you name the source, the authors and the model | required |
| Chatterbox | MIT. Every output carries an imperceptible Perth watermark | notice only |
| Edge TTS | Microsoft online service: your text is sent to Microsoft | notice only |
| F5-TTS | Code MIT; **pretrained weights CC-BY-NC-4.0** (non-commercial) | required |
| IndexTTS-2 | bilibili Model Use License (separate license above 100M monthly active users), and it loads the Amphion **MaskGCT** codec, which is **CC-BY-NC-4.0** | required |
| Piper | **GPL-3.0** engine; each voice has its own dataset license | required |
| Stable Audio 3 Small-SFX, Stable Audio Open 1.0 | **Stability AI Community License**: free, also commercially below USD 1M annual revenue; an Enterprise license above that. Small-SFX also uses Google's T5Gemma, under the **Gemma Terms of Use** | required |
| yt-dlp (optional, for links) and QuickJS-NG | Downloaded from their own releases: the yt-dlp program is GPL-3.0-or-later as a whole, QuickJS-NG is MIT | – |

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

**Updating from a version that had Qwen3-TTS and Kokoro built in:** open `/ui` and click **Install** on them once. Their models are already in your volume, so only the program files are downloaded. Also download the new `docker-compose.yml`: the old one doesn't list the sound models and sets `PRELOAD_ENGINES`.

## Uninstall

* **Stop and remove the server, keeping the downloaded data:** `docker compose down` (or `docker rm -f chorus-tts`).
* **Also delete all weights, voices and installed engines:** `docker compose down -v` (with `docker run`: `docker volume rm chorus-tts-data` after removing the container). This frees the most disk and can't be undone.
* **Remove the image:** `docker rmi ghcr.io/mynewwish/chorus-tts:latest`.

## Troubleshooting

To see what the server is doing, run `docker logs -f chorus-tts`.

| Problem | Fix |
|---|---|
| `could not select device driver "nvidia"` or no GPU in `nvidia-smi` | **Windows:** update the NVIDIA driver, run `wsl --update`, then restart Docker Desktop. **Linux:** install the NVIDIA Container Toolkit, run `sudo nvidia-ctk runtime configure --runtime=docker` and restart Docker. |
| HTTP 503, "the GPU is busy" | Another program uses the GPU's memory. Close it, wait, or use a smaller engine. |
| Requests hang while you are away | Windows went to sleep, which pauses Docker. Turn off sleep in the Windows power settings while the server is needed. |
| `port is already allocated` | Something else uses port 8555. Set `CHORUS_PORT=9000` in `.env` (or use `-p 9000:8000` with `docker run`). |
| An engine returns "not installed" or "disabled", or is missing from the model list | Install or enable it in the **Engines** tab in `/ui`. |
| Out of GPU memory | Set `QWEN_MODEL_SIZE=0.6B` and keep `MAX_ACTIVE_WORKERS=1`. |
| Audio links from MCP don't open | Set `PUBLIC_BASE_URL` to the address your client uses to reach the server. |

## Building from source

Want to build the image yourself, change the code or publish a release? See [DEVELOPMENT.md](DEVELOPMENT.md).
