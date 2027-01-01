"""What was created in the last day, for the History tab of /ui: one SQLite table on the data volume.

Used only from the event loop, so it needs no locks. A problem here is logged and never fails a request.
"""
from __future__ import annotations

import contextvars
import logging
import sqlite3
import time

from .config import settings

log = logging.getLogger("chorus-tts.history")

# Who asked: "api" (also the Playground), "mcp", or "test" (Test in /ui), which is not recorded.
source: contextvars.ContextVar[str] = contextvars.ContextVar("source", default="api")
PATH = settings.data_dir / "history.db"
KINDS = ("speech", "sound", "transcript", "video")
SHOWN_CHARS = 300


class History:
    def __init__(self) -> None:
        self.db: sqlite3.Connection | None = None

    def open(self) -> None:
        try:
            if not settings.history:        # turned off: also forget what was kept
                for suffix in ("", "-wal", "-shm"):
                    PATH.with_name(PATH.name + suffix).unlink(missing_ok=True)
                return
            db = sqlite3.connect(PATH, isolation_level=None)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA secure_delete=ON")       # deleted texts must not stay in the file
            db.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, kind TEXT, "
                       "source TEXT, engine TEXT, text TEXT, link TEXT, seconds REAL, error TEXT, file TEXT)")
            self.db = db
        except (OSError, sqlite3.Error):
            log.exception("history is not available")

    def close(self) -> None:
        if self.db:
            self.db.close()
            self.db = None

    def _run(self, sql: str, *args) -> sqlite3.Cursor | None:
        try:
            return self.db.execute(sql, args) if self.db else None
        except sqlite3.Error as e:
            log.warning("history: %s", e)
            return None

    def add(self, kind: str, engine: str | None, text: str, *, seconds: float | None = None, link: str | None = None,
            error: str | None = None, file: str | None = None) -> int | None:
        if source.get() == "test":
            return None
        cur = self._run("INSERT INTO history (at, kind, source, engine, text, link, seconds, error, file) "
                        "VALUES (?,?,?,?,?,?,?,?,?)", time.time(), kind, source.get(), engine, text, link, seconds, error, file)
        return cur.lastrowid if cur else None

    def set_file(self, entry: int | None, file: str) -> None:
        if entry is not None:
            self._run("UPDATE history SET file=? WHERE id=?", file, entry)

    def page(self, kind: str | None, before: int | None, limit: int) -> list[dict]:
        """Newest first, older than the entry `before`. Long texts are cut; `get` has all of it."""
        cur = self._run("SELECT *, length(text) > ? AS cut FROM history WHERE (? IS NULL OR kind=?) AND (? IS NULL OR id<?) "
                        "ORDER BY id DESC LIMIT ?", SHOWN_CHARS, kind, kind, before, before, limit)
        return [{**dict(r), "text": r["text"][:SHOWN_CHARS], "cut": bool(r["cut"])} for r in cur] if cur else []

    def counts(self) -> dict[str, int]:
        cur = self._run("SELECT kind, count(*) FROM history GROUP BY kind")
        return {r[0]: r[1] for r in cur} if cur else {}

    def get(self, entry: int) -> dict | None:
        cur = self._run("SELECT * FROM history WHERE id=?", entry)
        row = cur.fetchone() if cur else None
        return dict(row) if row else None

    def remove(self, entry: int) -> None:
        self._run("DELETE FROM history WHERE id=?", entry)

    def clear(self, before: float | None = None) -> None:
        self._run("DELETE FROM history WHERE ? IS NULL OR at < ?", before, before)
        self._run("PRAGMA wal_checkpoint(TRUNCATE)")     # the log also holds the deleted texts


history = History()
