"""Cache of judge verdicts, keyed by exactly what the model was asked.

The key is a hash of the model name, the system prompt and the user prompt (source course
plus its candidates). Re-ingesting a catalog, changing the prompt or switching model
changes the key, so a stale verdict is never served.
"""
from __future__ import annotations

import hashlib
import sqlite3
import time
from contextlib import closing
from typing import Optional

from . import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS judge_cache (
    key TEXT PRIMARY KEY,
    verdict_json TEXT NOT NULL,
    cost_usd REAL NOT NULL,
    created REAL NOT NULL
)"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.CACHE_DB)
    conn.execute(_SCHEMA)
    return conn


def key(model: str, system: str, user: str) -> str:
    return hashlib.sha256("\x1f".join((model, system, user)).encode("utf-8")).hexdigest()


def get(k: str) -> Optional[tuple[str, float]]:
    """Return (verdict_json, what the original call cost) or None."""
    with closing(_connect()) as conn:
        row = conn.execute("SELECT verdict_json, cost_usd FROM judge_cache WHERE key = ?", (k,)).fetchone()
    return (row[0], row[1]) if row else None


def put(k: str, verdict_json: str, cost_usd: float) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO judge_cache VALUES (?,?,?,?)",
                     (k, verdict_json, cost_usd, time.time()))


def size() -> int:
    with closing(_connect()) as conn:
        return conn.execute("SELECT COUNT(*) FROM judge_cache").fetchone()[0]


def clear() -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM judge_cache")
