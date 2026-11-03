"""Run the agent on a fixed task set with resource monitoring; save to SQLite.

Usage: python src/run_agent_tasks.py [--experiment NAME]

Before each task the script waits up to 60 s for background CPU < 15 %.
A run is valid only if that threshold was reached.
"""

import argparse
import json
import re
import time
from datetime import datetime

import pandas as pd

from agent import MAX_STEPS, MODEL, OPTIONS, run_agent
from db import model_is_loaded, monitor_columns, save_run
from monitor import ResourceMonitor, wait_for_idle

SAMPLE_INTERVAL = 0.5
IDLE_CPU_THRESHOLD = 15.0  # %
IDLE_TIMEOUT = 60.0        # s

# (task_type, task, accepted answers): success = final answer contains any accepted string
TASKS = [
    ("a_no_tool", "What is the capital of France?", ["paris"]),
    ("a_no_tool", "How many days are there in a week?", ["7", "seven"]),
    ("b_one_tool", "Calculate 1234 * 5678.", ["7006652"]),
    ("b_one_tool", "According to the lab documents, in what year was Project Aurora started?", ["2021"]),
    ("c_multi_tool",
     "Find the annual budget of Project Aurora in the lab documents, "
     "then calculate the monthly budget.", ["15500"]),
    ("c_multi_tool",
     "Find in the lab documents how many servers the Helios cluster has and how much RAM "
     "each server has, then calculate the total RAM of the cluster in GB.", ["768"]),
]


def normalize(text: str) -> str:
    """Lowercase and drop thousands separators so '15,500' matches '15500'."""
    return re.sub(r"(?<=\d)[,\s](?=\d{3})", "", text.lower())


def run_task(task_type: str, task: str, expected: list[str]) -> dict:
    bg_cpu, bg_ram_free, idle = wait_for_idle(IDLE_CPU_THRESHOLD, IDLE_TIMEOUT)
    cold_start = not model_is_loaded(MODEL, OPTIONS["num_ctx"])

    with ResourceMonitor(interval=SAMPLE_INTERVAL) as mon:
        start = time.perf_counter()
        res = run_agent(task)
        total_time = time.perf_counter() - start

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL,
        "task_type": task_type,
        "prompt_tokens": res.input_tokens,
        "num_ctx": OPTIONS["num_ctx"],
        "max_steps": MAX_STEPS,
        "concurrent_requests": 1,
        "cold_start": cold_start,
        "steps": res.steps,
        "tool_calls": res.tool_calls,
        "output_tokens": res.output_tokens,
        "success": res.finished and any(e in normalize(res.answer) for e in expected),
        "total_time_s": total_time,
        "tokens_per_s": res.tokens_per_s,
        **monitor_columns(mon.summary()),
        "background_cpu_percent": bg_cpu,
        "background_ram_free_mb": bg_ram_free,
        "valid": idle,
        "task_text": task,
        "final_answer": res.answer,
        "tool_call_args": json.dumps(res.tool_call_log, ensure_ascii=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="dev", help="experiment name (created if new)")
    args = parser.parse_args()

    rows = []
    for task_type, task, expected in TASKS:
        row = run_task(task_type, task, expected)
        row["run_id"] = save_run(args.experiment, row)
        rows.append(row)
        print(f"[{row['run_id']}] {task_type:13} success={row['success']!s:5} "
              f"valid={row['valid']!s:5} bg_cpu={row['background_cpu_percent']:.0f}% "
              f"{row['total_time_s']:.1f}s")

    cols = {
        "run_id": "id", "task_type": "type", "success": "ok", "valid": "valid",
        "cold_start": "cold", "steps": "steps", "tool_calls": "tools",
        "prompt_tokens": "in_tok", "output_tokens": "out_tok", "total_time_s": "time_s",
        "tokens_per_s": "tok/s", "background_cpu_percent": "bg_cpu%",
        "background_ram_free_mb": "bg_free_mb", "cpu_mean": "cpu%",
        "ollama_cpu_mean": "oll_cpu%", "ollama_ram_peak_mb": "oll_ram_pk", "gpu_mean": "gpu%",
    }
    print()
    print(pd.DataFrame(rows)[list(cols)].rename(columns=cols).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
