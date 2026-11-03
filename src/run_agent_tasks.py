"""Run the agent on a fixed task set with resource monitoring; save to SQLite."""

import re
import time
from datetime import datetime

import pandas as pd

from agent import MAX_STEPS, MODEL, OPTIONS, run_agent
from db import model_is_loaded, save_row
from monitor import ResourceMonitor

SAMPLE_INTERVAL = 0.5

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


def main() -> None:
    rows = []
    for task_type, task, expected in TASKS:
        cold_start = not model_is_loaded(MODEL, OPTIONS["num_ctx"])
        with ResourceMonitor(interval=SAMPLE_INTERVAL) as mon:
            start = time.perf_counter()
            res = run_agent(task)
            total_time = time.perf_counter() - start

        success = res.finished and any(e in normalize(res.answer) for e in expected)
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": MODEL,
            "num_ctx": OPTIONS["num_ctx"],
            "num_predict": OPTIONS["num_predict"],
            "max_steps": MAX_STEPS,
            "task_type": task_type,
            "task": task,
            "answer": res.answer,
            "success": success,
            "cold_start": cold_start,
            "total_time_s": total_time,
            "load_duration_s": res.load_duration_s,
            "steps": res.steps,
            "tool_calls": res.tool_calls,
            "tools_used": ",".join(res.tools_used),
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            **mon.summary(),
        }
        row["id"] = save_row("agent_runs", row)
        rows.append(row)
        print(f"[{row['id']}] {task_type:13} success={success!s:5} steps={res.steps} "
              f"tools={row['tools_used'] or '-'}  {total_time:.1f}s")
        print(f"     answer: {res.answer.strip()[:150]!r}")

    df = pd.DataFrame(rows)
    cols = {
        "id": "id", "task_type": "type", "success": "ok", "cold_start": "cold",
        "steps": "steps", "tool_calls": "tools", "input_tokens": "in_tok",
        "output_tokens": "out_tok", "total_time_s": "time_s",
        "cpu_percent_mean": "cpu%", "ollama_cpu_percent_mean": "oll_cpu%",
        "ollama_cpu_percent_peak": "oll_cpu%pk", "ram_mb_peak": "ram_pk",
        "ollama_ram_mb_peak": "oll_ram_pk", "gpu_util_percent_mean": "gpu%",
        "gpu_mem_mb_peak": "gpu_mem_pk",
    }
    print()
    print(df[list(cols)].rename(columns=cols).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
