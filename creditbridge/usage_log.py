"""Logs every LLM call (tokens, dollars, milliseconds) to SQLite for the cost dashboard."""
from __future__ import annotations

import sqlite3
import time
from contextlib import closing

from . import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    operation TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_ms INTEGER NOT NULL,
    attempts INTEGER NOT NULL,
    ok INTEGER NOT NULL,
    note TEXT
)"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.USAGE_DB)
    conn.execute(_SCHEMA)
    return conn


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * config.PRICE_INPUT_PER_MTOK + output_tokens * config.PRICE_OUTPUT_PER_MTOK) / 1_000_000


def record(operation: str, model: str, input_tokens: int, output_tokens: int,
           latency_ms: int, attempts: int, ok: bool, note: str = "") -> float:
    cost = cost_usd(input_tokens, output_tokens)
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT INTO llm_calls (ts, operation, model, input_tokens, output_tokens, cost_usd,"
            " latency_ms, attempts, ok, note) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (time.time(), operation, model, input_tokens, output_tokens, cost, latency_ms, attempts, int(ok), note),
        )
    return cost


def all_calls() -> list[dict]:
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM llm_calls ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def clear() -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM llm_calls")
