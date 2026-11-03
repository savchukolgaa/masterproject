"""One-off migration from the step 2/3 tables to the experiments/runs schema.

Old tables:
  runs        - step 2 benchmark (single generate call)  -> task_type "benchmark"
  agent_runs  - step 3 agent tasks
All old rows go into experiment "pilot" with valid = False, because they were
recorded without a background-load check. The database file is backed up first.
"""

import shutil
import sqlite3

from db import DB_PATH, SCHEMA, connect, get_or_create_experiment, insert_run

LEGACY_BENCH = "legacy_benchmark_runs"
PILOT_NOTES = "Steps 2-3 pilot runs, recorded before the background-load check. Not valid."


def table_columns(conn, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def migrate() -> None:
    conn = sqlite3.connect(DB_PATH)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    old_bench = "runs" in tables and "run_id" not in table_columns(conn, "runs")
    if not old_bench and "agent_runs" not in tables:
        print("Nothing to migrate: database already uses the new schema.")
        return

    backup = DB_PATH.with_name(DB_PATH.stem + "_pre_migration.db")
    conn.close()
    shutil.copy2(DB_PATH, backup)
    print(f"Backup: {backup}")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    with conn:  # one transaction: all or nothing
        if old_bench:
            conn.execute(f"ALTER TABLE runs RENAME TO {LEGACY_BENCH}")
        conn.executescript(SCHEMA)
        pilot = get_or_create_experiment(conn, "pilot", PILOT_NOTES)
        n = 0

        if old_bench:
            for r in conn.execute(f"SELECT * FROM {LEGACY_BENCH} ORDER BY id").fetchall():
                insert_run(conn, {
                    "experiment_id": pilot, "timestamp": r["timestamp"], "model": r["model"],
                    "task_type": "benchmark", "concurrent_requests": 1,
                    "cold_start": r["cold_start"], "steps": 1, "tool_calls": 0,
                    "output_tokens": r["eval_count"], "total_time_s": r["total_time_s"],
                    "tokens_per_s": r["tokens_per_sec"],
                    "cpu_mean": r["cpu_percent_mean"], "cpu_peak": r["cpu_percent_peak"],
                    "ram_mean_mb": r["ram_mb_mean"], "ram_peak_mb": r["ram_mb_peak"],
                    "gpu_mean": r["gpu_util_percent_mean"], "gpu_peak": r["gpu_util_percent_peak"],
                    "gpu_mem_mean_mb": r["gpu_mem_mb_mean"], "gpu_mem_peak_mb": r["gpu_mem_mb_peak"],
                    "valid": False,
                })
                n += 1
            conn.execute(f"DROP TABLE {LEGACY_BENCH}")

        if "agent_runs" in tables:
            for r in conn.execute("SELECT * FROM agent_runs ORDER BY id").fetchall():
                insert_run(conn, {
                    "experiment_id": pilot, "timestamp": r["timestamp"], "model": r["model"],
                    "task_type": r["task_type"], "prompt_tokens": r["input_tokens"],
                    "num_ctx": r["num_ctx"], "max_steps": r["max_steps"],
                    "concurrent_requests": 1, "cold_start": r["cold_start"],
                    "steps": r["steps"], "tool_calls": r["tool_calls"],
                    "output_tokens": r["output_tokens"], "success": r["success"],
                    "total_time_s": r["total_time_s"],
                    # generation time was not recorded in step 3, so tokens_per_s is unknown
                    "cpu_mean": r["cpu_percent_mean"], "cpu_peak": r["cpu_percent_peak"],
                    "ram_mean_mb": r["ram_mb_mean"], "ram_peak_mb": r["ram_mb_peak"],
                    "gpu_mean": r["gpu_util_percent_mean"], "gpu_peak": r["gpu_util_percent_peak"],
                    "gpu_mem_mean_mb": r["gpu_mem_mb_mean"], "gpu_mem_peak_mb": r["gpu_mem_mb_peak"],
                    "ollama_cpu_mean": r["ollama_cpu_percent_mean"],
                    "ollama_ram_peak_mb": r["ollama_ram_mb_peak"],
                    "valid": False,
                })
                n += 1
            conn.execute("DROP TABLE agent_runs")

    print(f"Migrated {n} rows into experiment 'pilot' (valid=False).")


def backfill_pilot_text() -> None:
    """Fill task_text / final_answer of pilot rows from the pre-migration backup.

    Rows are matched on (timestamp, task_type). Tool-call arguments were never
    recorded in the pilot, so tool_call_args stays NULL. Only empty fields are filled.
    """
    backup = DB_PATH.with_name(DB_PATH.stem + "_pre_migration.db")
    if not backup.exists():
        print("No backup found; skipping text backfill.")
        return

    old = sqlite3.connect(backup)
    source = [(ts, "benchmark", prompt, None)
              for ts, prompt in old.execute("SELECT timestamp, prompt FROM runs")]
    source += old.execute("SELECT timestamp, task_type, task, answer FROM agent_runs").fetchall()
    old.close()

    with connect() as conn:  # connect() adds the new columns if missing
        updated = 0
        for ts, task_type, task, answer in source:
            cur = conn.execute(
                """UPDATE runs SET task_text = COALESCE(task_text, ?),
                                   final_answer = COALESCE(final_answer, ?)
                   WHERE timestamp = ? AND task_type = ?
                     AND experiment_id = (SELECT experiment_id FROM experiments WHERE name = 'pilot')
                     AND (task_text IS NULL OR final_answer IS NULL)""",
                (task, answer, ts, task_type),
            )
            updated += cur.rowcount
    print(f"Backfilled text for {updated} pilot rows.")


if __name__ == "__main__":
    migrate()
    backfill_pilot_text()
