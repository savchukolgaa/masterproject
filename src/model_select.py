"""Model selection test: tool-calling behaviour of candidate models.

Usage: python src/model_select.py --model MODEL [--think-off] [--experiment model_select]
       python src/model_select.py --report [--screening] [--experiment model_screening]

Setup (fixed in advance):
  - temperature 0, num_ctx 2048, 256 tokens per response, max 5 steps, default prompt
  - 4 phrasings per task type, 10 runs per type (phrasings cycled), 30 runs per model
  - no waiting for low background CPU: this tests behaviour, not resource usage.
    Background CPU is still measured (1 s) and valid = background CPU < 15 %.

Selection criterion: highest overall success_strict, at least 50 % strict success in
every task type, and average total time per request under 30 s. Ties go to the
faster/lighter model.
"""

import argparse
import json
import time
from datetime import datetime

import pandas as pd
import psutil

from agent import MAX_STEPS, OPTIONS, run_agent
from db import connect, model_is_loaded, monitor_columns, save_run
from monitor import ResourceMonitor
from run_agent_tasks import answer_correct, tools_as_intended
from tasks import TASKS

EXPERIMENT = "model_select"
RUNS_PER_TYPE = 10
SELECT_OPTIONS = {"temperature": 0}
MIN_STRICT_PER_TYPE = 0.5
MAX_AVG_TIME_S = 30.0
# Screening for experiment_2 (model_screening): include every model that fits in memory
# and has overall strict success >= 30 %; then keep size/vendor spread, max 5 models.
SCREEN_MIN_STRICT = 0.30
SCREEN_RAM_LIMIT_MB = 16 * 1024



def schedule() -> list[tuple[str, str, list[str], str | None]]:
    """10 runs per task type, cycling through its phrasings, types interleaved."""
    runs = []
    for i in range(RUNS_PER_TYPE):
        for task_type, phrasings in TASKS.items():
            task, expected, tool = phrasings[i % len(phrasings)]
            runs.append((task_type, task, expected, tool))
    return runs


def run_one(model: str, think: bool | None, task_type: str, task: str,
            expected: list[str], expected_tool: str | None) -> dict:
    bg_cpu = psutil.cpu_percent(interval=1.0)
    bg_ram_free = psutil.virtual_memory().available / 2**20
    cold_start = not model_is_loaded(model, OPTIONS["num_ctx"])

    with ResourceMonitor(interval=0.5) as mon:
        start = time.perf_counter()
        res = run_agent(task, model=model, think=think, options=SELECT_OPTIONS)
        total_time = time.perf_counter() - start

    success = res.finished and answer_correct(res.answer, expected)
    strict = success and tools_as_intended(task_type, res.tool_call_log, expected, expected_tool)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model, "task_type": task_type, "prompt_tokens": res.input_tokens,
        "num_ctx": OPTIONS["num_ctx"], "max_steps": MAX_STEPS, "concurrent_requests": 1,
        "cold_start": cold_start, "steps": res.steps, "tool_calls": res.tool_calls,
        "output_tokens": res.output_tokens, "success": success, "success_strict": strict,
        "total_time_s": total_time, "tokens_per_s": res.tokens_per_s,
        **monitor_columns(mon.summary()),
        "background_cpu_percent": bg_cpu, "background_ram_free_mb": bg_ram_free,
        "valid": bg_cpu < 15.0, "task_text": task, "final_answer": res.answer,
        "tool_call_args": json.dumps(res.tool_call_log, ensure_ascii=False),
        "prompt_variant": "default",
    }
    row["truncated"] = res.truncated  # printed only, not stored
    return row


def run_model(model: str, think: bool | None, experiment: str, limit: int | None) -> None:
    plan = schedule()[:limit] if limit else schedule()
    for n, (task_type, task, expected, tool) in enumerate(plan, 1):
        row = run_one(model, think, task_type, task, expected, tool)
        truncated = row.pop("truncated")
        run_id = save_run(experiment, row)
        print(f"{n:2}/{len(plan)} [{run_id}] {task_type:12} strict={row['success_strict']!s:5} "
              f"ok={row['success']!s:5} trunc={truncated!s:5} steps={row['steps']} "
              f"tools={row['tool_calls']} {row['total_time_s']:.1f}s")


def report(experiment: str, screening: bool = False) -> None:
    with connect() as conn:
        df = pd.read_sql(
            "SELECT r.* FROM runs r JOIN experiments e USING (experiment_id) WHERE e.name = ?",
            conn, params=(experiment,))
    if df.empty:
        print("No runs.")
        return
    per_type = df.pivot_table(index="model", columns="task_type", values="success_strict",
                              aggfunc="mean")
    summary = df.groupby("model").agg(
        runs=("run_id", "count"),
        strict=("success_strict", "mean"),
        success=("success", "mean"),
        time_s=("total_time_s", "mean"),
        tok_s=("tokens_per_s", "mean"),
        ollama_ram_peak_mb=("ollama_ram_peak_mb", "max"),
        steps=("steps", "mean"),
        tool_calls=("tool_calls", "mean"),
    )
    table = (per_type * 100).round(0).add_prefix("strict%_").join(summary)
    table["strict"] = (table["strict"] * 100).round(0)
    table["success"] = (table["success"] * 100).round(0)
    if screening:
        # Screening rule (fixed in advance): fits in 16 GB RAM and overall strict >= 30 %.
        table["passes"] = (
            (summary["strict"] >= SCREEN_MIN_STRICT)
            & (summary["ollama_ram_peak_mb"] < SCREEN_RAM_LIMIT_MB)
            & (summary["runs"] >= 3 * RUNS_PER_TYPE)
        )
    else:
        table["passes"] = (
            (per_type.min(axis=1) >= MIN_STRICT_PER_TYPE)
            & (summary["time_s"] < MAX_AVG_TIME_S)
            & (summary["runs"] >= 3 * RUNS_PER_TYPE)
        )
    print(table.round(1).to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--think-off", action="store_true", help="think=False plus /no_think")
    p.add_argument("--experiment", default=EXPERIMENT)
    p.add_argument("--limit", type=int, help="run only the first N scheduled tasks (probe)")
    p.add_argument("--report", action="store_true")
    p.add_argument("--screening", action="store_true",
                   help="with --report: apply the screening rule (strict >= 30 %%, fits 16 GB)")
    args = p.parse_args()
    if args.report:
        report(args.experiment, args.screening)
    else:
        run_model(args.model, False if args.think_off else None, args.experiment, args.limit)


if __name__ == "__main__":
    main()
