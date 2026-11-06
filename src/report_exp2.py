"""Report on one model's runs in experiment_2, plus a CSV export.

Usage: python src/report_exp2.py --model granite8b [--experiment experiment_2]

Prints the following, then writes results/exports/<experiment>_<alias>.csv:
- groups and runs (requests) done, out of 486 groups / 1134 requests;
- valid count, overall and per task type and num_ctx;
- average background CPU (corrected and raw);
- cold starts;
- the first and last row time, and the sessions.

The CSV holds all rows of that model in that experiment, without the long text columns
(task_text, final_answer, tool_call_args).

collect2.py calls report() at the end of each session and appends it to the log.
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from collect2 import DEFAULT_PASSES, build_schedule, resolve_model
from db import DB_PATH
from export import LONG_TEXT_COLUMNS, flatten_text, write_csv

EXPORT_DIR = Path(__file__).resolve().parent.parent / "results" / "exports"


def load(experiment: str, model: str) -> pd.DataFrame:
    # Read-only connection: safe while a collection session is writing.
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        return pd.read_sql(
            "SELECT e.name AS experiment, r.* FROM runs r JOIN experiments e "
            "USING (experiment_id) WHERE e.name = ? AND r.model = ? ORDER BY r.run_id",
            conn, params=(experiment, model))
    finally:
        conn.close()


def breakdown(df: pd.DataFrame, col: str) -> str:
    g = df.groupby(col).agg(runs=("run_id", "count"), valid=("valid", "sum"))
    return ", ".join(f"{k}: {int(r.runs)} ({int(r.valid)} valid)" for k, r in g.iterrows())


def report(experiment: str, alias: str, export: bool = True) -> list[str]:
    spec = resolve_model(alias)
    schedule = build_schedule(42, DEFAULT_PASSES, spec)
    total_requests = sum(g["concurrency"] for g in schedule)
    df = load(experiment, spec["model"])
    lines = [f"report {experiment} / {spec['model']}:"]
    if "session_id" not in df.columns:  # database not yet migrated
        df["session_id"] = None
    if df.empty:
        return lines + ["  no runs yet"]
    groups = df["group_key"].nunique()
    lines += [
        f"  runs done {len(df)} / {total_requests} (groups {groups} / {len(schedule)})",
        f"  valid {int(df['valid'].sum())} / {len(df)}",
        f"  per task type: {breakdown(df, 'task_type')}",
        f"  per num_ctx: {breakdown(df, 'num_ctx')}",
        f"  background CPU mean: corrected {df['background_cpu_corrected'].mean():.1f} %, "
        f"raw {df['background_cpu_percent'].mean():.1f} %",
        f"  cold starts: {df.groupby('group_key')['cold_start'].max().sum():.0f} groups "
        f"({int(df['cold_start'].sum())} rows)",
        f"  start {df['timestamp'].min()}, end {df['timestamp'].max()}",
        f"  sessions: {', '.join(df['session_id'].dropna().unique()) or 'none recorded'}",
    ]
    if export:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        path = EXPORT_DIR / f"{experiment}_{spec['alias']}.csv"
        out = df.drop(columns=[c for c in LONG_TEXT_COLUMNS if c in df.columns])
        ok = write_csv(flatten_text(out), path)
        lines.append(f"  export: {path.relative_to(EXPORT_DIR.parent.parent)}"
                     + ("" if ok else " (skipped: file is open/locked)"))
    return lines


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="lfm3, granite3b or granite8b")
    p.add_argument("--experiment", default="experiment_2")
    p.add_argument("--no-export", action="store_true")
    args = p.parse_args()
    print("\n".join(report(args.experiment, args.model, not args.no_export)))


if __name__ == "__main__":
    main()
