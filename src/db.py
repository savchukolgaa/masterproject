"""SQLite storage: experiments and runs.

Set the MASTERPROJECT_DB environment variable to use a different database file
(e.g. for testing).
"""

import os
import sqlite3
from datetime import datetime
from pathlib import Path

import ollama

DEFAULT_DB = Path(__file__).resolve().parent.parent / "results" / "benchmark.db"
DB_PATH = Path(os.environ.get("MASTERPROJECT_DB", DEFAULT_DB))

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL UNIQUE,
    created_at    TEXT NOT NULL,
    notes         TEXT,
    description   TEXT,
    started_at    TEXT,
    finished_at   TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id          INTEGER NOT NULL REFERENCES experiments(experiment_id),
    timestamp              TEXT NOT NULL,
    model                  TEXT NOT NULL,
    task_type              TEXT NOT NULL,
    prompt_tokens          INTEGER,
    num_ctx                INTEGER,
    max_steps              INTEGER,
    concurrent_requests    INTEGER NOT NULL DEFAULT 1,
    cold_start             INTEGER,
    steps                  INTEGER,
    tool_calls             INTEGER,
    output_tokens          INTEGER,
    success                INTEGER,
    total_time_s           REAL,
    tokens_per_s           REAL,
    cpu_mean               REAL,
    cpu_peak               REAL,
    ram_mean_mb            REAL,
    ram_peak_mb            REAL,
    gpu_mean               REAL,
    gpu_peak               REAL,
    gpu_mem_mean_mb        REAL,
    gpu_mem_peak_mb        REAL,
    ollama_cpu_mean        REAL,
    ollama_ram_peak_mb     REAL,
    background_cpu_percent REAL,
    background_ram_free_mb REAL,
    valid                  INTEGER NOT NULL,
    task_text              TEXT,
    final_answer           TEXT,
    tool_call_args         TEXT,  -- JSON list of {"step", "name", "arguments", "output"}
    success_strict         INTEGER,  -- answer correct AND tools used as intended
    prompt_variant         TEXT,     -- agent system prompt ("default", "strong")
    num_predict            INTEGER,  -- max tokens per response
    temperature            REAL,
    prompt_length          TEXT,     -- "short", "medium", "long" (neutral padding)
    padding_words          INTEGER,  -- words of neutral padding added to the task
    combo_key              TEXT,     -- grid combination id, used to resume collection
    background_cpu_corrected REAL,   -- background CPU minus Ollama/project/Claude Code
    pass_number            INTEGER,  -- collection pass (1 pass = 81 combinations)
    block_order            TEXT,     -- block order of that pass
    -- experiment_2: per-request rows inside a group of concurrent requests
    group_key              TEXT,     -- one group = concurrent_requests requests started together
    request_index          INTEGER,  -- 0 .. concurrent_requests-1
    start_offset_s         REAL,     -- request start relative to group start
    group_wall_s           REAL,     -- wall time of the whole group
    load_duration_s        REAL,     -- Ollama model load time (sum over steps)
    prompt_eval_duration_s REAL,     -- Ollama prompt processing time (sum over steps)
    eval_duration_s        REAL,     -- Ollama generation time (sum over steps)
    system_ram_start_mb    REAL,     -- system RAM used when the group started
    ollama_ram_start_mb    REAL,     -- Ollama processes RAM when the group started
    ollama_cpu_peak        REAL,
    ollama_ram_mean_mb     REAL,
    think                  INTEGER,  -- 0 = thinking disabled, NULL = model default
    num_ctx_effective      INTEGER,  -- context size Ollama actually loaded (may exceed num_ctx)
    session_id             TEXT      -- collection session that wrote the row
);
"""

# Columns added after the first version of the schema: (name, SQL type).
ADDED_COLUMNS = [
    ("task_text", "TEXT"), ("final_answer", "TEXT"), ("tool_call_args", "TEXT"),
    ("success_strict", "INTEGER"), ("prompt_variant", "TEXT"),
    ("num_predict", "INTEGER"), ("temperature", "REAL"), ("prompt_length", "TEXT"),
    ("padding_words", "INTEGER"), ("combo_key", "TEXT"),
    ("background_cpu_corrected", "REAL"), ("pass_number", "INTEGER"), ("block_order", "TEXT"),
    ("group_key", "TEXT"), ("request_index", "INTEGER"), ("start_offset_s", "REAL"),
    ("group_wall_s", "REAL"), ("load_duration_s", "REAL"), ("prompt_eval_duration_s", "REAL"),
    ("eval_duration_s", "REAL"), ("system_ram_start_mb", "REAL"),
    ("ollama_ram_start_mb", "REAL"), ("ollama_cpu_peak", "REAL"),
    ("ollama_ram_mean_mb", "REAL"), ("think", "INTEGER"), ("num_ctx_effective", "INTEGER"),
    ("session_id", "TEXT"),
]
EXPERIMENT_ADDED_COLUMNS = [
    ("description", "TEXT"), ("started_at", "TEXT"), ("finished_at", "TEXT"),
]

RUN_COLUMNS = [
    "experiment_id", "timestamp", "model", "task_type", "prompt_tokens", "num_ctx",
    "max_steps", "concurrent_requests", "cold_start", "steps", "tool_calls",
    "output_tokens", "success", "total_time_s", "tokens_per_s", "cpu_mean", "cpu_peak",
    "ram_mean_mb", "ram_peak_mb", "gpu_mean", "gpu_peak", "gpu_mem_mean_mb",
    "gpu_mem_peak_mb", "ollama_cpu_mean", "ollama_ram_peak_mb",
    "background_cpu_percent", "background_ram_free_mb", "valid",
    "task_text", "final_answer", "tool_call_args", "success_strict", "prompt_variant",
    "num_predict", "temperature", "prompt_length", "padding_words", "combo_key",
    "background_cpu_corrected", "pass_number", "block_order",
    "group_key", "request_index", "start_offset_s", "group_wall_s", "load_duration_s",
    "prompt_eval_duration_s", "eval_duration_s", "system_ram_start_mb",
    "ollama_ram_start_mb", "ollama_cpu_peak", "ollama_ram_mean_mb", "think",
    "num_ctx_effective", "session_id",
]


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    for table, added in (("runs", ADDED_COLUMNS), ("experiments", EXPERIMENT_ADDED_COLUMNS)):
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for name, sql_type in added:
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_combo ON runs (experiment_id, combo_key)")
    return conn


def get_or_create_experiment(conn: sqlite3.Connection, name: str, notes: str | None = None) -> int:
    row = conn.execute("SELECT experiment_id FROM experiments WHERE name = ?", (name,)).fetchone()
    if row:
        return row[0]
    cur = conn.execute(
        "INSERT INTO experiments (name, created_at, notes) VALUES (?, ?, ?)",
        (name, datetime.now().isoformat(timespec="seconds"), notes),
    )
    return cur.lastrowid


def insert_run(conn: sqlite3.Connection, run: dict) -> int:
    """Insert one run. Unknown keys are rejected; missing columns are stored as NULL."""
    unknown = set(run) - set(RUN_COLUMNS)
    if unknown:
        raise KeyError(f"unknown run columns: {sorted(unknown)}")
    values = [run.get(c) for c in RUN_COLUMNS]
    values = [int(v) if isinstance(v, bool) else v for v in values]
    placeholders = ", ".join("?" for _ in RUN_COLUMNS)
    cur = conn.execute(f"INSERT INTO runs ({', '.join(RUN_COLUMNS)}) VALUES ({placeholders})", values)
    return cur.lastrowid


def save_run(experiment: str, run: dict) -> int:
    with connect() as conn:
        run = {**run, "experiment_id": get_or_create_experiment(conn, experiment)}
        return insert_run(conn, run)


def monitor_columns(stats: dict) -> dict:
    """Map ResourceMonitor.summary() keys to runs table columns."""
    return {
        "cpu_mean": stats["cpu_percent_mean"],
        "cpu_peak": stats["cpu_percent_peak"],
        "ram_mean_mb": stats["ram_mb_mean"],
        "ram_peak_mb": stats["ram_mb_peak"],
        "gpu_mean": stats["gpu_util_percent_mean"],
        "gpu_peak": stats["gpu_util_percent_peak"],
        "gpu_mem_mean_mb": stats["gpu_mem_mb_mean"],
        "gpu_mem_peak_mb": stats["gpu_mem_mb_peak"],
        "ollama_cpu_mean": stats["ollama_cpu_percent_mean"],
        "ollama_cpu_peak": stats["ollama_cpu_percent_peak"],
        "ollama_ram_mean_mb": stats["ollama_ram_mb_mean"],
        "ollama_ram_peak_mb": stats["ollama_ram_mb_peak"],
    }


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
