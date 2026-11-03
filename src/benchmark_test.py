"""Benchmark: send one prompt to llama3.2:3b, monitor resources, save to SQLite.

Usage: python src/benchmark_test.py [--experiment NAME]
"""

import argparse
import time
from datetime import datetime

import ollama

from db import model_is_loaded, monitor_columns, save_run
from monitor import ResourceMonitor, print_summary, wait_for_idle

MODEL = "llama3.2:3b"
PROMPT = "Explain in a few sentences what machine learning is."
SAMPLE_INTERVAL = 0.5  # seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="dev", help="experiment name (created if new)")
    args = parser.parse_args()

    bg_cpu, bg_ram_free, idle = wait_for_idle()
    cold_start = not model_is_loaded(MODEL)

    with ResourceMonitor(interval=SAMPLE_INTERVAL) as mon:
        start = time.perf_counter()
        response = ollama.generate(model=MODEL, prompt=PROMPT)
        total_time = time.perf_counter() - start

    eval_count = response.eval_count or 0
    eval_duration_s = (response.eval_duration or 0) / 1e9
    tokens_per_s = eval_count / eval_duration_s if eval_duration_s else None
    stats = mon.summary()

    run_id = save_run(args.experiment, {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL,
        "task_type": "benchmark",
        "prompt_tokens": response.prompt_eval_count,
        "concurrent_requests": 1,
        "cold_start": cold_start,
        "steps": 1,
        "tool_calls": 0,
        "output_tokens": eval_count,
        "total_time_s": total_time,
        "tokens_per_s": tokens_per_s,
        **monitor_columns(stats),
        "background_cpu_percent": bg_cpu,
        "background_ram_free_mb": bg_ram_free,
        "valid": idle,
        "task_text": PROMPT,
        "final_answer": response.response,
    })

    print(f"Run id:           {run_id}")
    print(f"Valid:            {idle} (background CPU {bg_cpu:.1f} %, free RAM {bg_ram_free:.0f} MB)")
    print(f"Cold start:       {cold_start}")
    print(f"Total time:       {total_time:.2f} s (load {(response.load_duration or 0) / 1e9:.2f} s)")
    print(f"Tokens generated: {eval_count}")
    print(f"Tokens/second:    {tokens_per_s or 0:.2f}")
    print(f"Samples:          {stats['n_samples']} (every {SAMPLE_INTERVAL} s)")
    print_summary(stats)


if __name__ == "__main__":
    main()
