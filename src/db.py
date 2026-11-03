"""SQLite storage: one row per run. Tables and new columns are created on demand."""

import sqlite3
from pathlib import Path

import ollama

DB_PATH = Path(__file__).resolve().parent.parent / "results" / "benchmark.db"


def _sql_type(value) -> str:
    if isinstance(value, (bool, int)):
        return "INTEGER"
    if isinstance(value, float):
        return "REAL"
    return "TEXT"


def save_row(table: str, row: dict) -> int:
    """Insert row into table, creating the table or missing columns if needed."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id INTEGER PRIMARY KEY AUTOINCREMENT)")
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for col, value in row.items():
            if col not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {_sql_type(value)}")
        cols = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        values = [int(v) if isinstance(v, bool) else v for v in row.values()]
        cur = conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({placeholders})", values)
        return cur.lastrowid


def model_is_loaded(model: str, num_ctx: int | None = None) -> bool:
    """True if Ollama has the model in memory (with the given context size, if set).

    Ollama reloads the model when num_ctx changes, so a different context size
    counts as not loaded.
    """
    for m in ollama.ps().models:
        if m.model == model:
            ctx = getattr(m, "context_length", None)
            return num_ctx is None or ctx is None or ctx == num_ctx
    return False
