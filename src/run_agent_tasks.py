"""Run the agent on a fixed task set with resource monitoring; save to SQLite.

Usage:
  python src/run_agent_tasks.py [--experiment NAME] [--model MODEL] [--prompt default|strong]

Before each task the script waits up to 60 s for background CPU < 15 %.
A run is valid only if that threshold was reached.

Two success metrics are stored:
  success        - the final answer contains the expected value
  success_strict - success AND the tools were used as intended for the task type:
                   a_no_tool:    no tool calls
                   b_one_tool:   exactly one call, to the expected tool
                   c_multi_tool: search_documents, then in a LATER step a calculator
                                 call whose result is the expected value
"""

import argparse
import json
import re
import time
from datetime import datetime

import pandas as pd

from agent import MAX_STEPS, MODEL, OPTIONS, SYSTEM_PROMPTS, run_agent
from db import model_is_loaded, monitor_columns, save_run
from monitor import ResourceMonitor, wait_for_idle

SAMPLE_INTERVAL = 0.5
IDLE_CPU_THRESHOLD = 15.0  # %
IDLE_TIMEOUT = 60.0        # s
IDLE_RETRIES = 5           # idle waits per task with --require-valid

# (task_type, task, accepted answers, expected tool for b_one_tool)
TASKS = [
    ("a_no_tool", "What is the capital of France?", ["paris"], None),
    ("a_no_tool", "How many days are there in a week?", ["7", "seven"], None),
    ("b_one_tool", "Calculate 1234 * 5678.", ["7006652"], "calculator"),
    ("b_one_tool", "According to the lab documents, in what year was Project Aurora started?",
     ["2021"], "search_documents"),
    ("c_multi_tool",
     "Find the annual budget of Project Aurora in the lab documents, "
     "then calculate the monthly budget.", ["15500"], None),
    ("c_multi_tool",
     "Find in the lab documents how many servers the Helios cluster has and how much RAM "
     "each server has, then calculate the total RAM of the cluster in GB.", ["768"], None),
]


def normalize(text: str) -> str:
    """Lowercase and drop thousands separators so '15,500' matches '15500'."""
    return re.sub(r"(?<=\d)[,\s](?=\d{3})", "", str(text).lower())


def answer_correct(answer: str, expected: list[str]) -> bool:
    return any(e in normalize(answer) for e in expected)


def same_number(output: str, expected: list[str]) -> bool:
    """Calculator output equals one of the expected values (numeric, float-tolerant)."""
    out = normalize(output)
    for e in expected:
        try:
            if abs(float(out) - float(e)) <= 1e-6 * max(1.0, abs(float(e))):
                return True
        except ValueError:
            if out == e:
                return True
    return False


def tools_as_intended(task_type: str, calls: list[dict], expected: list[str],
                      expected_tool: str | None) -> bool:
    if task_type == "a_no_tool":
        return not calls
    if task_type == "b_one_tool":
        return len(calls) == 1 and calls[0]["name"] == expected_tool
    if task_type == "c_multi_tool":
        search_steps = [c["step"] for c in calls if c["name"] == "search_documents"]
        if not search_steps:
            return False
        first_search = min(search_steps)
        return any(
            c["name"] == "calculator" and c["step"] > first_search
            and same_number(c["output"], expected)
            for c in calls
        )
    raise ValueError(f"unknown task_type {task_type}")


def run_task(task_type: str, task: str, expected: list[str], expected_tool: str | None,
             model: str, prompt_variant: str, require_valid: bool = False) -> dict | None:
    """Run one task. With require_valid, retry the idle wait up to IDLE_RETRIES times
    and return None (task skipped) if the background CPU never drops below threshold."""
    for attempt in range(IDLE_RETRIES if require_valid else 1):
        bg_cpu, bg_ram_free, idle = wait_for_idle(IDLE_CPU_THRESHOLD, IDLE_TIMEOUT)
        if idle:
            break
        if require_valid:
            print(f"  background CPU {bg_cpu:.0f}% after wait {attempt + 1}/{IDLE_RETRIES}")
    if require_valid and not idle:
        return None
    cold_start = not model_is_loaded(model, OPTIONS["num_ctx"])
    think = False if model.startswith("qwen3") else None  # see README: thinking disabled

    with ResourceMonitor(interval=SAMPLE_INTERVAL) as mon:
        start = time.perf_counter()
        res = run_agent(task, model=model, prompt_variant=prompt_variant, think=think)
        total_time = time.perf_counter() - start

    success = res.finished and answer_correct(res.answer, expected)
    strict = success and tools_as_intended(task_type, res.tool_call_log, expected, expected_tool)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "task_type": task_type,
        "prompt_tokens": res.input_tokens,
        "num_ctx": OPTIONS["num_ctx"],
        "max_steps": MAX_STEPS,
        "concurrent_requests": 1,
        "cold_start": cold_start,
        "steps": res.steps,
        "tool_calls": res.tool_calls,
        "output_tokens": res.output_tokens,
        "success": success,
        "success_strict": strict,
        "total_time_s": total_time,
        "tokens_per_s": res.tokens_per_s,
        **monitor_columns(mon.summary()),
        "background_cpu_percent": bg_cpu,
        "background_ram_free_mb": bg_ram_free,
        "valid": idle,
        "task_text": task,
        "final_answer": res.answer,
        "tool_call_args": json.dumps(res.tool_call_log, ensure_ascii=False),
        "prompt_variant": prompt_variant,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="dev", help="experiment name (created if new)")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--prompt", default="default", choices=sorted(SYSTEM_PROMPTS))
    parser.add_argument("--require-valid", action="store_true",
                        help="skip a task instead of running it when the machine is not idle")
    args = parser.parse_args()

    rows = []
    for task_type, task, expected, expected_tool in TASKS:
        row = run_task(task_type, task, expected, expected_tool, args.model, args.prompt,
                       args.require_valid)
        if row is None:
            print(f"[skipped] {task_type}: background CPU never dropped below "
                  f"{IDLE_CPU_THRESHOLD:.0f}%")
            continue
        row["run_id"] = save_run(args.experiment, row)
        rows.append(row)
        calls = [(c["step"], c["name"], c["arguments"]) for c in json.loads(row["tool_call_args"])]
        print(f"[{row['run_id']}] {args.model} {args.prompt:7} {task_type:13} "
              f"success={row['success']!s:5} strict={row['success_strict']!s:5} "
              f"valid={row['valid']!s:5} {row['total_time_s']:.1f}s  calls={calls}")

    cols = {
        "run_id": "id", "task_type": "type", "success": "ok", "success_strict": "strict",
        "valid": "valid", "steps": "steps", "tool_calls": "tools", "prompt_tokens": "in_tok",
        "output_tokens": "out_tok", "total_time_s": "time_s", "tokens_per_s": "tok/s",
        "background_cpu_percent": "bg_cpu%", "ollama_cpu_mean": "oll_cpu%",
        "ollama_ram_peak_mb": "oll_ram_pk",
    }
    print()
    print(pd.DataFrame(rows)[list(cols)].rename(columns=cols).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
