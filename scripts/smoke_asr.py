"""Smoke test for speech to text.

usage: python scripts/smoke_asr.py [base_url] [out_dir] [engine]
Needs Kokoro (it speaks the clips), Qwen3-TTS (automatic transcripts of saved voices) and the ASR engine
(default: qwen3-asr) installed, httpx, and ffmpeg for the video and long-clip checks. For a moment it disables
all speech-to-text engines, so nobody else should use the server. In the container everything is there:
  docker exec chorus-tts-test python scripts/smoke_asr.py http://localhost:8000 /tmp/asr
Takes a few minutes: it also transcribes a recording of about 8 minutes.
With the `openai` package installed, the endpoint is also called through the OpenAI client.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
ENG = sys.argv[3] if len(sys.argv) > 3 else "qwen3-asr"
KEY = os.getenv("API_KEY")
os.makedirs(OUT, exist_ok=True)
c = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {KEY}"} if KEY else {}, timeout=1800)
PATH = "/v1/audio/transcriptions"
TEXT = "The quick brown fox jumps over the lazy dog near the river bank."
ZH = "今天天气很好，我们一起去公园散步吧。"


def speak(text: str, voice: str, fmt: str) -> bytes:
    r = c.post("/v1/audio/speech", json={"model": "kokoro", "voice": voice, "input": text, "response_format": fmt})
    assert r.status_code == 200, r.text
    return r.content


def transcribe(data: bytes, name: str = "clip.wav", **form) -> httpx.Response:
    return c.post(PATH, files={"file": (name, data)}, data={"model": ENG, **form})


def words(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def same(got: str, want: str, ratio: float = 0.94) -> bool:
    """Small models may miss a letter; a missing or invented word must fail."""
    return SequenceMatcher(None, words(got), words(want), autojunk=False).ratio() >= (1 if ENG == "qwen3-asr" else ratio)


def ffmpeg(*args: str, out: str) -> bytes:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, f"{OUT}/{out}"], check=True)
    with open(f"{OUT}/{out}", "rb") as f:
        return f.read()


def rejected(r: httpx.Response, *parts: str) -> None:
    assert r.status_code == 400 and all(p in r.text for p in parts), (r.status_code, r.text[:400])


info = c.get(f"/v1/models/{ENG}").json()
KNOWS_LANGUAGE = ENG not in ("parakeet", "cohere-nano")      # these do not say which language they heard
wav = speak(TEXT, "af_heart", "wav")
with open(f"{OUT}/clip.wav", "wb") as f:
    f.write(wav)

# --- transcripts
r = transcribe(wav, language="en")
assert r.status_code == 200 and same(r.json()["text"], TEXT), (r.status_code, r.text[:400])
print("ok json:", r.json())
r = transcribe(wav)
assert r.json()["language"] == ("en" if KNOWS_LANGUAGE else None) and same(r.json()["text"], TEXT), r.text
if "zh" in info["languages"]:
    zh_wav = speak(ZH, "zf_xiaobei", "wav")
    r = transcribe(zh_wav)
    assert r.json()["language"] == ("zh" if KNOWS_LANGUAGE else None) and same(r.json()["text"], ZH, 0.75), r.text    # Whisper may write 氣 for 气
    r = transcribe(zh_wav, language="Chinese", response_format="srt")
    assert r.status_code == 200 and same("".join(r.text.splitlines()[2:]), ZH, 0.75), r.text
    print("ok Chinese, also as subtitles")
print("ok language detected" if KNOWS_LANGUAGE else "ok without a language")
r = transcribe(wav, response_format="text")
assert r.headers["content-type"].startswith("text/plain") and same(r.text, TEXT), r.text
print("ok text")
r = transcribe(wav, model="whisper-1")
assert r.status_code == 200 and same(r.json()["text"], TEXT), r.text
print("ok OpenAI model name")

# --- inputs
for fmt in ("mp3", "opus", "aac", "flac"):
    r = transcribe(speak(TEXT, "af_heart", fmt), f"clip.{fmt}")
    assert r.status_code == 200 and same(r.json()["text"], TEXT), (fmt, r.text)
# An ordinary mp4 has its index at the end, so it cannot be decoded from a pipe.
video = ffmpeg("-f", "lavfi", "-i", "color=size=64x64:rate=10", "-i", f"{OUT}/clip.wav", "-shortest", out="clip.mp4")
r = transcribe(video, "clip.mp4")
assert r.status_code == 200 and same(r.json()["text"], TEXT), r.text
print("ok mp3, opus, aac, flac, mp4 video")
r = transcribe(ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "3", out="silence.wav"))
assert r.status_code == 200 and r.json()["text"] == "", r.text
print("ok silence gives an empty transcript")

# --- long recordings
def sentences(n: int) -> str:
    who = ["The harbor master", "A tired gardener", "My older sister", "The night train", "Every new student",
           "The village baker", "A curious engineer"]
    did = ["walked slowly across the wooden bridge", "forgot the umbrella beside the window",
           "counted the boats before breakfast", "listened to the rain for an hour", "carried three heavy boxes upstairs"]
    why = ["because the weather was changing", "while everyone else was still asleep", "and then wrote a long letter home",
           "before the market opened on Tuesday"]
    return " ".join(f"{who[i % 7]} {did[i % 5]} {why[i % 4]}." for i in range(n))


def engine_on_gpu() -> bool:
    return next(e["on_gpu"] for e in c.get("/admin/engines").json()["data"] if e["name"] == ENG)


def wait_for(state: bool, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while engine_on_gpu() != state:
        assert time.monotonic() < deadline, f"{ENG} should {'be on' if state else 'have left'} the GPU"
        time.sleep(0.5)


spoken = sentences(85)
with open(f"{OUT}/long.mp3", "wb") as f:
    f.write(speak(spoken, "af_heart", "mp3"))
with open(f"{OUT}/long.mp3", "rb") as f:
    long_clip = f.read()
with ThreadPoolExecutor() as pool:
    job = pool.submit(transcribe, long_clip, "long.mp3")
    time.sleep(3)
    t0 = time.monotonic()
    speak("Is it my turn already?", "af_heart", "wav")
    # Fast engines finish within the 30 s that an engine may keep the GPU while others wait.
    assert not job.done() or time.monotonic() - t0 < 35, "another engine had to wait for the whole recording"
    r = job.result()
assert r.status_code == 200 and r.json()["duration"] > 400, r.text[:400]
want, got = (re.findall(r"[a-z]+", t.lower()) for t in (spoken, r.json()["text"]))
diff = [d for d in SequenceMatcher(None, want, got, autojunk=False).get_opcodes() if d[0] != "equal"]
wrong = sum(max(b - a, d - e) for _, a, b, e, d in diff)
assert wrong <= len(want) * (0.01 if ENG == "qwen3-asr" else 0.05), [(op, want[a:b], got[e:d]) for op, a, b, e, d in diff]
print(f"ok long recording: {r.json()['duration']:.0f}s, {wrong} of {len(want)} words differ; other engines get a turn")
r = transcribe(ffmpeg("-f", "lavfi", "-i", "anoisesrc=r=16000:a=0.1", "-t", "400", out="noise.mp3"))
assert r.status_code == 200, r.text
print("ok long recording without a pause")

# --- subtitles. A known sentence follows the long recording and 10 s of silence, so its time is known.
def seconds(name: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f"{OUT}/{name}"],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


def edges(name: str) -> tuple[float, float]:
    """Where the sound in a clip starts and ends."""
    out = subprocess.run(["ffmpeg", "-i", f"{OUT}/{name}", "-af", "silencedetect=n=-40dB:d=0.15", "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", out)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", out)]
    return (ends[0] if starts and starts[0] <= 0.05 else 0.0), (starts[-1] if len(starts) > 1 else seconds(name))


ffmpeg("-i", f"{OUT}/long.mp3", "-ac", "1", "-ar", "24000", out="long.wav")
joined = ffmpeg("-i", f"{OUT}/long.wav", "-i", f"{OUT}/clip.wav", "-filter_complex",
                "[0]apad=pad_dur=10[a];[a][1]concat=v=0:a=1", "-ar", "24000", out="joined.flac")
r = transcribe(joined, "joined.flac", response_format="verbose_json", **{"timestamp_granularities[]": ["segment", "word"]})
assert r.status_code == 200, r.text
timed = r.json()
for part in (timed["segments"], timed["words"]):
    assert part and all(0 <= x["start"] <= x["end"] <= timed["duration"] + 1.01 for x in part), part[-3:]
    assert all(a["start"] <= b["start"] for a, b in zip(part, part[1:]))
assert all(a["end"] <= b["start"] for a, b in zip(timed["segments"], timed["segments"][1:])), "subtitles overlap"
assert max(len(x["text"]) for x in timed["segments"]) <= 90 and max(x["end"] - x["start"] for x in timed["segments"]) <= 10
assert words("".join(x["text"] for x in timed["segments"])) == words(timed["text"]), "the subtitles are not the transcript"
at = seconds("long.wav") + 10
fox = max(i for i, w in enumerate(timed["words"]) if words(w["word"]) == "the" and w["start"] < at + 1)
first, last = edges("clip.wav")
off = (edges("long.wav")[0] - timed["words"][0]["start"], at + first - timed["words"][fox]["start"],
       at + last - timed["words"][-1]["end"])
assert all(abs(x) < 0.6 for x in off), (off, timed["words"][:3], timed["words"][fox:])
print("ok timestamps: off by %.2f s at the start, %.2f s and %.2f s at the end of %.0f s" % (*off, timed["duration"]))
r = transcribe(wav, response_format="verbose_json")
assert r.json()["segments"] and "words" not in r.json(), r.text
srt, vtt = transcribe(wav, response_format="srt").text, transcribe(wav, response_format="vtt").text
assert re.match(r"1\n00:00:0\d,\d{3} --> 00:00:0\d,\d{3}\nThe quick", srt), srt
assert re.match(r"WEBVTT\n\n00:00:0\d\.\d{3} --> 00:00:0\d\.\d{3}\nThe quick", vtt), vtt
assert transcribe(open(f"{OUT}/silence.wav", "rb").read(), response_format="srt").text.strip() == ""
if ENG.startswith("qwen3-asr"):
    rejected(transcribe(wav, language="hi", response_format="srt"), "timestamps", "'zh'")
print("ok srt and vtt")

# --- voices saved without a transcript get one
if "qwen3" in c.get("/health").json()["engines"]:
    def save(**form) -> dict:
        r = c.post("/v1/audio/voices", files={"audio": ("ref.wav", wav)}, data={"name": "smoke_auto", "overwrite": "true", **form})
        assert r.status_code == 200, r.text
        return r.json()

    usable = [e["name"] for e in c.get("/admin/engines").json()["data"]
              if e["type"] == "asr" and e["name"] in c.get("/health").json()["engines"]]
    try:
        made = save()
        assert made["ref_text_auto"] and same(made["ref_text"], TEXT), made
        made = save(reference_text="My own words.")
        assert made["ref_text"] == "My own words." and "ref_text_auto" not in made, made
        for e in usable:
            c.post(f"/admin/engines/{e}/enabled", json={"enabled": False})
        assert save()["ref_text"] is None
    finally:
        for e in usable:
            c.post(f"/admin/engines/{e}/enabled", json={"enabled": True})
        c.delete("/v1/audio/voices/smoke_auto")
    print("ok automatic transcript for a saved voice")

if os.getenv("GPU_IDLE_SECONDS", "0") == "0" and info["gpu"]:
    def give_up(call) -> None:
        """Disconnect in the middle; the engine must stop long before it could have finished."""
        wait_for(False, 60)
        with ThreadPoolExecutor() as pool:
            job = pool.submit(call)
            wait_for(True, 60)
            try:
                job.result()
                raise AssertionError("finished before the client gave up")
            except httpx.TimeoutException:
                pass
        wait_for(False, 30)

    hour = ffmpeg("-stream_loop", "7", "-i", f"{OUT}/long.mp3", "-c", "copy", out="hour.mp3")
    give_up(lambda: c.post(PATH, files={"file": ("hour.mp3", hour)}, data={"model": ENG}, timeout=20))
    rpc_body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "transcribe", "arguments": {"audio": base64.b64encode(hour[:len(hour) // 2]).decode(), "model": ENG}}}
    give_up(lambda: c.post("/mcp", headers={"Accept": "application/json, text/event-stream"}, json=rpc_body, timeout=20))
    print("ok the work stops when the client disconnects, also over MCP")

# --- clear errors
limit = info["max_seconds"]
rejected(transcribe(ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", str(limit + 5), "-b:a", "8k",
                           out="too_long.mp3")), f"{limit / 60:g} minutes", "ASR_MAX_MINUTES")
rejected(transcribe(b"this is not audio"), "audio")
url = httpx.URL(BASE)
conn = http.client.HTTPConnection(url.host, url.port or 80, timeout=30)     # announces a huge file, sends nothing
conn.putrequest("POST", PATH)
for name, value in (("Content-Type", "multipart/form-data; boundary=x"), ("Content-Length", str(1 << 50)),
                    ("Authorization", f"Bearer {KEY}")):
    conn.putheader(name, value)
conn.endheaders()
answer = conn.getresponse()
assert answer.status == 413 and b"ASR_MAX_UPLOAD_MB" in answer.read(), answer.status
rejected(transcribe(ffmpeg("-f", "lavfi", "-i", "color=size=64x64:rate=10", "-t", "1", out="mute.mp4")), "audio")
rejected(transcribe(wav, language="xx"), "xx")
rejected(transcribe(wav, response_format="yaml"), "yaml")
rejected(transcribe(wav, model="no-such-model"), "no-such-model")
rejected(transcribe(wav, model="kokoro"), "/v1/audio/speech")
rejected(c.post("/v1/audio/speech", json={"model": ENG, "input": "x"}), PATH)
rejected(c.post("/v1/audio/sound-effects", json={"model": ENG, "prompt": "x"}), PATH)
rejected(transcribe(wav, model="tts-1"), "/v1/audio/speech")
rejected(c.post("/v1/audio/speech", json={"model": "whisper-1", "input": "x"}), PATH)
rejected(c.post("/v1/audio/sound-effects", json={"model": "whisper-1", "prompt": "x"}), PATH)
print("ok clear errors, and engine types are kept apart")


# --- MCP
def rpc(method: str, **params) -> dict:
    r = c.post("/mcp", headers={"Accept": "application/json, text/event-stream"},
               json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    return r.json()["result"]


def tool_listed() -> bool:
    return "transcribe" in [t["name"] for t in rpc("tools/list")["tools"]]


assert tool_listed()
out = rpc("tools/call", name="transcribe", arguments={"audio": base64.b64encode(wav).decode()})
assert same(json.loads(out["content"][0]["text"])["text"], TEXT), out
out = rpc("tools/call", name="transcribe", arguments={"audio": base64.b64encode(wav).decode(), "model": ENG, "response_format": "srt"})
assert " --> " in json.loads(out["content"][0]["text"])["subtitles"], out
out = rpc("tools/call", name="transcribe", arguments={"audio": f"{BASE}/files/missing.mp3"})
assert out["isError"] and "404" in out["content"][0]["text"], out
others = [e["name"] for e in c.get("/admin/engines").json()["data"] if e["type"] == "asr" and e["name"] != ENG]
if not any(e in c.get("/health").json()["engines"] for e in others):
    try:
        assert c.post(f"/admin/engines/{ENG}/enabled", json={"enabled": False}).status_code == 200
        assert not tool_listed()
        rejected(transcribe(wav), "disabled")
    finally:
        c.post(f"/admin/engines/{ENG}/enabled", json={"enabled": True})
print("ok mcp transcribe, listed only while an ASR engine is available")

try:
    import openai
except ImportError:
    print("skipped: the openai package is not installed")
else:
    client = openai.OpenAI(base_url=f"{BASE}/v1", api_key=KEY or "none")
    with open(f"{OUT}/clip.wav", "rb") as f:
        assert words(client.audio.transcriptions.create(model="whisper-1", file=f).text) == words(TEXT)
    with open(f"{OUT}/clip.wav", "rb") as f:
        text = client.audio.transcriptions.create(model=ENG, file=f, language="en", response_format="text")
    assert words(text) == words(TEXT), text
    print("ok OpenAI client")
print("ALL OK")
