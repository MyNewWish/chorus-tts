"""Get the audio or the video behind a link with yt-dlp, an optional add-on on the data volume (installed from /ui).

yt-dlp opens whatever addresses a page names, so it only reaches the internet through a proxy in this
process, which refuses local and private addresses on every connection, redirects included.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import json
import logging
import os
import re
import shutil
import signal
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .config import settings

log = logging.getLogger("chorus-tts.links")

ADDON_DIR = settings.data_dir / "yt-dlp"
VERSIONS = ADDON_DIR / "versions.json"      # written last: the add-on is installed when it exists
# QuickJS runs the JavaScript YouTube needs. File name -> (GitHub repository, file of its latest release)
FILES = {"yt-dlp": ("yt-dlp/yt-dlp", "yt-dlp_linux"), "qjs": ("quickjs-ng/quickjs", "qjs-linux-x86_64")}
DOWNLOAD_SECONDS = 3600                     # a server that sends very slowly must not keep a request forever
_downloads: set[Path] = set()               # folders of running downloads; yt-dlp reads its own file while it runs


# --------------------------------------------------------------------------- the add-on
def status() -> dict:
    try:
        versions = json.loads(VERSIONS.read_text("utf-8"))
    except (OSError, ValueError):
        versions = {}
    return {"installed": bool(versions), "version": versions.get("yt-dlp"),
            "bytes": sum(f.stat().st_size for f in ADDON_DIR.glob("*")) if versions else 0}


def _check_unused() -> None:
    if _downloads:
        raise RuntimeError("a link is being downloaded; try again when it has finished")


async def install(job) -> dict:
    """Install the latest release, or update to it. The working version stays until the new files are checked."""
    new = ADDON_DIR / "new"
    await asyncio.to_thread(shutil.rmtree, new, True)
    new.mkdir(parents=True)
    versions = {}
    try:
        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
            for name, (repo, asset) in FILES.items():
                r = await client.get(f"https://api.github.com/repos/{repo}/releases/latest")
                r.raise_for_status()
                release = r.json()
                info = next(a for a in release["assets"] if a["name"] == asset)
                versions[name] = release["tag_name"]
                job.write(f"downloading {repo} {release['tag_name']} ({info['size'] / 1e6:.0f} MB)")
                digest = hashlib.sha256()
                with (new / name).open("wb") as f:
                    async with client.stream("GET", info["browser_download_url"]) as r:
                        r.raise_for_status()
                        async for part in r.aiter_bytes():
                            digest.update(part)
                            f.write(part)
                if f"sha256:{digest.hexdigest()}" != info["digest"]:
                    raise RuntimeError(f"the checksum of {asset} does not match its release")
                (new / name).chmod(0o755)
        for cmd in ([str(new / "yt-dlp"), "--version"], [str(new / "qjs"), "-e", "1"]):
            code, _, err = await _run(cmd, new)
            if code:
                raise RuntimeError(f"the new {Path(cmd[0]).name} does not run: {err[-300:]}")
        job.write("checksums match, and both programs run")
        (new / VERSIONS.name).write_text(json.dumps(versions), "utf-8")
        _check_unused()
        for name in (*FILES, VERSIONS.name):
            (new / name).replace(ADDON_DIR / name)
    finally:
        await asyncio.to_thread(shutil.rmtree, new, True)
    return versions


async def uninstall(job) -> dict:
    _check_unused()
    freed = status()["bytes"]
    await asyncio.to_thread(shutil.rmtree, ADDON_DIR, True)
    job.write(f"freed {freed / 1e6:.0f} MB")
    return {"freed_bytes": freed}


# --------------------------------------------------------------------------- downloading
# Other protocols, such as rtmp, would go around the proxy.
_OVER_PROXY = "[protocol~='^(http|m3u8)']"
AUDIO = ["--format", f"ba{_OVER_PROXY}/b{_OVER_PROXY}", "--format-sort", "+res"]   # with a picture only if there is no other
VIDEO = ["--format", f"bv*{_OVER_PROXY}+ba{_OVER_PROXY}/b{_OVER_PROXY}", "--format-sort", "res:1080,vcodec:h264,acodec:aac"]


async def download(url: str, folder: Path, video: bool = False) -> tuple[list[Path], dict]:
    """Save the one video or episode at `url` in `folder`: its audio, or with `video` also the picture, which can
    be a second file. Returns the files and the `title` and `duration`. Cancelling stops the download."""
    try:
        parts = urlsplit(url.strip())
        valid = parts.scheme in ("http", "https") and parts.hostname
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("url must be an http or https link")
    if not status()["installed"]:
        raise ValueError("links need the yt-dlp add-on. Install it from /ui or POST /admin/yt-dlp")
    minutes, megabytes = settings.asr_max_minutes, settings.asr_max_upload_mb
    _downloads.add(folder)
    try:
        async with _public_proxy() as proxy:
            code, out, err = await _run([
                str(ADDON_DIR / "yt-dlp"), "--ignore-config", "--no-cache-dir", "--no-progress", "--no-update", "--color", "never",
                "--js-runtimes", f"quickjs:{ADDON_DIR / 'qjs'}", "--proxy", proxy.url, "--socket-timeout", "30",
                # It would hand some streams to ffmpeg, which can open connections of its own.
                "--ffmpeg-location", "/nonexistent",
                *(VIDEO if video else AUDIO),
                # Look for a second item first and stop (exit code 101) if there is one: that is a playlist.
                "--no-playlist", "--playlist-items", "2,1", "--break-match-filters", "playlist_index<=?1",
                "--fixup", "never", "--no-mtime",
                "--match-filters", f"!is_live & duration<=?{minutes * 60:.0f}",
                "--no-simulate", "--print", "pre_process:%(.{is_live,duration,title})j",
                "--output", str(folder / "media.%(ext)s"), "--", url.strip()], folder, lambda: proxy.received > megabytes << 20)
    finally:
        _downloads.discard(folder)
    if proxy.received > megabytes << 20:
        raise ValueError(f"the file behind the link is too large: at most {megabytes} MB are supported (ASR_MAX_UPLOAD_MB)")
    info = next((json.loads(line) for line in out.splitlines() if line.startswith("{")), {})
    files = [f for f in folder.glob("media.*") if f.suffix != ".part"]
    if code == 0 and files:
        return files, info
    if proxy.refused:
        raise ValueError(f"the link leads to a local or private address, which is not allowed: {proxy.refused[0]}")
    if code is None:
        raise ValueError(f"the download took longer than {DOWNLOAD_SECONDS // 60} minutes")
    if code == 101:
        raise ValueError("the link is a playlist or channel; use the link of one video or episode")
    if info.get("is_live"):
        raise ValueError("live streams are not supported")
    if (info.get("duration") or 0) > minutes * 60:
        raise ValueError(f"the recording is too long: at most {minutes:g} minutes are supported (ASR_MAX_MINUTES)")
    log.warning("yt-dlp failed (%s): %s", code, err[-2000:])
    raise ValueError(f"could not get the {'video' if video else 'audio'} behind the link: {_reason(err)}")


def _reason(err: str) -> str:
    """yt-dlp's last error, without its hints about command line options."""
    errors = [line[7:] for line in err.splitlines() if line.startswith("ERROR: ")]
    text = errors[-1] if errors else "nothing found"
    return re.split(r"\s*(?:Use --|See +https?://|; please report|\(caused by)", text)[0][:300]


async def _run(cmd: list[str], folder: Path, stop=lambda: False) -> tuple[int | None, str, str]:
    """Run yt-dlp; returns (exit code, output, errors). The code is None when it had to be stopped."""
    # It unpacks itself into TMPDIR, so whatever a killed one leaves is deleted with the folder. It gets none of
    # our environment, which can hold secrets.
    env = {"PATH": os.environ["PATH"], "HOME": str(folder), "TMPDIR": str(folder / "tmp"), "LANG": "C.UTF-8"}
    (folder / "tmp").mkdir(exist_ok=True)
    proc = await asyncio.create_subprocess_exec(*cmd, cwd=folder, env=env, stdin=asyncio.subprocess.DEVNULL,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                                                start_new_session=True)
    result = asyncio.ensure_future(proc.communicate())
    deadline = time.monotonic() + DOWNLOAD_SECONDS
    try:
        while not (await asyncio.wait({result}, timeout=1))[0]:
            if stop() or time.monotonic() > deadline:
                return None, "", ""
        out, err = result.result()
        return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)      # also what it started, such as ffmpeg
        await asyncio.wait({result}, timeout=5)


# --------------------------------------------------------------------------- proxy
@dataclass
class _Proxy:
    url: str = ""
    refused: list[str] = field(default_factory=list)     # hosts that are not public
    received: int = 0                                    # bytes from the internet


@contextlib.asynccontextmanager
async def _public_proxy():
    """An HTTP proxy that connects to public addresses only."""
    proxy = _Proxy()
    tasks: set[asyncio.Task] = set()

    async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, count: bool) -> None:
        try:
            while data := await reader.read(65536):
                proxy.received += len(data) * count
                writer.write(data)
                await writer.drain()
            writer.write_eof()
        except (OSError, RuntimeError):      # uvloop raises RuntimeError when the other side has closed
            pass

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        tasks.add(asyncio.current_task())            # type: ignore[arg-type]
        up = None
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
            line, _, headers = head.partition("\r\n")
            method, target, version = line.split(" ")
            connect = method == "CONNECT"
            url = urlsplit(f"//{target}" if connect else target)
            host, port = url.hostname or "", url.port or (443 if connect else 80)
            address = await _public_address(host, port)
            if address is None:
                proxy.refused.append(host)
                writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return await writer.drain()
            # To the address that was checked: a second lookup could give another one.
            up, upstream = await asyncio.wait_for(asyncio.open_connection(address, port), 30)
            if connect:
                writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
            else:       # one request per connection, as the next one could be for another host
                headers = re.sub(r"(?im)^(proxy-)?connection:.*\r\n", "", headers)
                path = (url.path or "/") + (f"?{url.query}" if url.query else "")
                upstream.write(f"{method} {path} {version}\r\nConnection: close\r\n{headers}".encode("latin-1"))
            try:
                await asyncio.gather(pipe(reader, upstream, False), pipe(up, writer, True))
            finally:
                upstream.close()
        except (OSError, RuntimeError, ValueError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass        # yt-dlp sees a closed connection and reports it
        finally:
            writer.close()
            tasks.discard(asyncio.current_task())    # type: ignore[arg-type]

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        proxy.url = "http://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
        yield proxy
    finally:
        server.close()
        for t in list(tasks):
            t.cancel()


async def _public_address(host: str, port: int) -> str | None:
    """An IPv4 address of `host` to connect to, or None when any of them is not public. Raises OSError when
    there is no such host."""
    if ":" in host:
        return None                                  # literal IPv6 address
    found = await asyncio.get_running_loop().getaddrinfo(host, port, family=socket.AF_INET, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(f[4][0]) for f in found]
    if any(not a.is_global or a.is_multicast for a in addresses):
        return None
    return str(addresses[0])
