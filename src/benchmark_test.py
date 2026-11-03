"""Benchmark: send one prompt to llama3.2:3b, monitor resources, save to SQLite."""

import time
from datetime import datetime

import ollama

from db import model_is_loaded, save_row
from monitor import ResourceMonitor, print_summary

MODEL = "llama3.2:3b"
PROMPT = "Explain in a few sentences what machine learning is."
SAMPLE_INTERVAL = 0.5  # seconds


def main() -> None:
    cold_start = not model_is_loaded(MODEL)

    with ResourceMonitor(interval=SAMPLE_INTERVAL) as mon:
        start = time.perf_counter()
        response = ollama.generate(model=MODEL, prompt=PROMPT)
        total_time = time.perf_counter() - start

    eval_count = response.eval_count or 0
    eval_duration_s = (response.eval_duration or 0) / 1e9
    tokens_per_sec = eval_count / eval_duration_s if eval_duration_s else 0.0
    stats = mon.summary()

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL,
        "prompt": PROMPT,
        "cold_start": cold_start,
        "total_time_s": total_time,
        "load_duration_s": (response.load_duration or 0) / 1e9,
        "eval_count": eval_count,
        "tokens_per_sec": tokens_per_sec,
        **stats,
    }
    run_id = save_row("runs", row)

    print(f"Run id:           {run_id}")
    print(f"Cold start:       {cold_start}")
    print(f"Total time:       {total_time:.2f} s (load {row['load_duration_s']:.2f} s)")
    print(f"Tokens generated: {eval_count}")
    print(f"Tokens/second:    {tokens_per_sec:.2f}")
    print(f"Samples:          {stats['n_samples']} (every {SAMPLE_INTERVAL} s)")
    print_summary(stats)


if __name__ == "__main__":
    main()
