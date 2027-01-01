"""Subtitles from the word times of a transcript: short, readable segments, as SRT or WebVTT."""
from __future__ import annotations

import re
import unicodedata

from .audio import NO_SPACES
from .engines.base import Word

MAX_WIDTH = 84          # of one subtitle, shown as two lines; a Chinese or Japanese character counts as 2
MAX_SECONDS = 7.0
PAUSE = 0.8             # silence that starts a new subtitle
MIN_SECONDS = 1.0       # shown at least this long, unless the next one comes earlier

_CLOSING = "\"'”’»)]）」』】"
_SENTENCE_END = re.compile(rf"[.!?。！？…।؟][{re.escape(_CLOSING)}]*$")
_CLAUSE_END = re.compile(rf"[,;:，；：、،–—-][{re.escape(_CLOSING)}]*$")


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 0 if unicodedata.combining(c) else 1 for c in text)


def _text(words: list[Word]) -> str:
    return "".join(w.text for w in words).strip()


def merge_words(parts: list[Word]) -> list[Word]:
    """Engines time parts of words; join those that belong together. A part starts a new word after a
    space, and in scripts without spaces always. Punctuation stays with the word before it, an opening
    bracket or quote with the one after it."""
    out: list[Word] = []
    for p in parts:
        bare = p.text.strip()
        if not bare:
            if out and p.text:
                out[-1].text += " "
            continue
        opening = unicodedata.category(bare[0]) in ("Ps", "Pi")
        symbol = not opening and not any(unicodedata.category(c)[0] in "LN" for c in bare)
        spaced = p.text[0].isspace() or bool(out) and out[-1].text[-1].isspace()
        after_opening = bool(out) and unicodedata.category(out[-1].text[-1]) in ("Ps", "Pi")
        glued = not spaced and not (NO_SPACES.match(bare[0]) or out and NO_SPACES.match(out[-1].text[-1]))
        if out and (after_opening or symbol and not spaced or glued):
            out[-1].text += p.text
            out[-1].end = max(out[-1].end, p.end)
        else:
            out.append(Word(p.text, p.start, p.end))
    return out


def _split(words: list[Word]) -> list[list[Word]]:
    """Halve a sentence until every part fits: best after a comma or at a pause, and near the middle."""
    if _width(_text(words)) <= MAX_WIDTH and words[-1].end - words[0].start <= MAX_SECONDS or len(words) < 2:
        return [words]
    total = _width(_text(words))

    def score(i: int) -> float:
        balance = abs(_width(_text(words[:i])) / total - 0.5)
        gap = min(max(words[i].start - words[i - 1].end, 0), 0.5)
        return balance - (0.25 if _CLAUSE_END.search(words[i - 1].text.strip()) else 0) - gap / 2

    i = min(range(1, len(words)), key=score)
    return _split(words[:i]) + _split(words[i:])


def segments(words: list[Word]) -> list[dict]:
    """Readable pieces of the transcript: [{id, start, end, text}] in seconds."""
    sentences: list[list[Word]] = []
    for w in words:
        last = sentences[-1][-1] if sentences else None
        if last is None or w.start - last.end > PAUSE or _SENTENCE_END.search(last.text.strip()) and (
                w.text[0].isspace() or last.text[-1].isspace() or NO_SPACES.match(last.text.strip()[-1])):
            sentences.append([w])
        else:
            sentences[-1].append(w)
    out: list[dict] = []
    for part in (p for s in sentences for p in _split(s)):
        start = max(part[0].start, out[-1]["end"] if out else 0)
        out.append({"id": len(out), "start": round(start, 3), "end": round(max(part[-1].end, start + 0.05), 3),
                    "text": _text(part)})
    for cur, nxt in zip(out, [*out[1:], None]):
        want = max(cur["end"], cur["start"] + MIN_SECONDS)
        cur["end"] = round(min(want, nxt["start"]) if nxt and nxt["start"] > cur["start"] else want, 3)
    return out


def _lines(text: str) -> str:
    """Two lines of similar length when it is too long for one."""
    if _width(text) <= MAX_WIDTH // 2:
        return text
    cuts = [i for i in range(1, len(text)) if text[i].isspace()]
    if not cuts:            # not before punctuation, and not inside a word or number of another script
        cuts = [i for i in range(1, len(text)) if NO_SPACES.match(text[i - 1])
                and unicodedata.category(text[i])[0] == "L"] or [len(text) // 2]
    half = _width(text) / 2
    i = min(cuts, key=lambda i: abs(_width(text[:i]) - half))
    return f"{text[:i].rstrip()}\n{text[i:].lstrip()}"


def _stamp(seconds: float, comma: bool) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{',' if comma else '.'}{ms % 1000:03}"


def render(segs: list[dict], fmt: str) -> str:
    """fmt: srt or vtt."""
    srt = fmt == "srt"
    blocks = [] if srt else ["WEBVTT\n"]
    for s in segs:
        text = _lines(s["text"])
        if not srt:
            text = text.replace("&", "&amp;").replace("<", "&lt;")
        blocks.append((f"{s['id'] + 1}\n" if srt else "")
                      + f"{_stamp(s['start'], srt)} --> {_stamp(s['end'], srt)}\n{text}\n")
    return "\n".join(blocks)
