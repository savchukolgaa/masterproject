"""Data collection over a parameter grid, meant to run overnight.

Usage:
  python src/collect.py [--experiment experiment_1] [--hours 8] [--limit N]
                        [--description TEXT] [--notes TEXT] [--seed 42]

Grid (one run per combination, 810 in total):
  task: all 10 phrasings of each task type (a, b, c)      -> 30 tasks
  x num_ctx: 1024, 2048, 4096
  x max response tokens (num_predict): 128, 256, 512
  x prompt length: short (no padding), medium (150 words), long (500 words)
Model granite4.1:3b, temperature 0.7, concurrency 1, order shuffled with a fixed seed.

Before each run the script waits up to 60 s for background CPU < 15 % and stores
background_cpu_percent, background_ram_free_mb, cold_start and valid.

Restarting with the same experiment name resumes: completed combinations (combo_key)
are skipped. Progress is logged to results/logs/<experiment>.log. The session stops
after --hours or when the grid is done. Windows idle sleep is blocked while running.
"""

import argparse
import ctypes
import itertools
import json
import logging
import random
import sys
import time
from datetime import datetime
from pathlib import Path

from agent import MAX_STEPS, MODEL, run_agent
from db import connect, get_or_create_experiment, insert_run, model_is_loaded, monitor_columns
from monitor import ResourceMonitor, wait_for_idle
from run_agent_tasks import answer_correct, tools_as_intended
from tasks import TASKS

NUM_CTX = [1024, 2048, 4096]
NUM_PREDICT = [128, 256, 512]
PADDING_WORDS = {"short": 0, "medium": 150, "long": 500}
TEMPERATURE = 0.7
CONCURRENCY = 1
IDLE_CPU_THRESHOLD = 15.0
IDLE_TIMEOUT = 60.0
MAX_CONSECUTIVE_ERRORS = 5
LOG_DIR = Path(__file__).resolve().parent.parent / "results" / "logs"

# Neutral filler: no numbers, no instructions, unrelated to the lab documents.
_NEUTRAL_SENTENCES = [
    "A quiet library is a pleasant place to read and think.",
    "Many people enjoy walking in the park on a calm afternoon.",
    "Trees along the river change colour slowly through the seasons.",
    "A cup of tea can make a long morning feel more relaxed.",
    "Some travellers prefer trains because they can watch the landscape.",
    "Gardens need regular care, sunlight and patience.",
    "Old bridges often show how builders worked in earlier times.",
    "Soft music in the background helps some people focus.",
    "Clouds over the hills moved slowly with the wind.",
    "Fresh bread from a small bakery smells wonderful in the morning.",
]


def padding_text(n_words: int) -> str:
    words = itertools.cycle(" ".join(_NEUTRAL_SENTENCES).split())
    return " ".join(next(words) for _ in range(n_words))


def build_prompt(task: str, prompt_length: str) -> tuple[str, int]:
    n = PADDING_WORDS[prompt_length]
    if n == 0:
        return task, 0
    return (f"Background text (not related to the task, ignore it):\n{padding_text(n)}\n\n"
            f"Task: {task}"), n


def build_grid(seed: int) -> list[dict]:
    grid = []
    for task_type, phrasings in TASKS.items():
        for idx, (task, expected, tool) in enumerate(phrasings):
            for ctx, n_pred, length in itertools.product(NUM_CTX, NUM_PREDICT, PADDING_WORDS):
                grid.append({
                    "key": f"{task_type}|{idx}|ctx{ctx}|np{n_pred}|{length}",
                    "task_type": task_type, "task": task, "expected": expected,
                    "expected_tool": tool, "num_ctx": ctx, "num_predict": n_pred,
                    "prompt_length": length,
                })
    random.Random(seed).shuffle(grid)
    return grid


# ---------------------------------------------------------------- Windows sleep

_ES_CONTINUOUS, _ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def prevent_sleep(on: bool) -> None:
    """Block (or allow again) idle sleep on Windows. Lid-close and power-button
    actions are not affected."""
    if sys.platform == "win32":
        flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


# ---------------------------------------------------------------- one run

def run_combo(c: dict, model: str) -> dict:
    bg_cpu, bg_ram_free, idle = wait_for_idle(IDLE_CPU_THRESHOLD, IDLE_TIMEOUT)
    cold_start = not model_is_loaded(model, c["num_ctx"])
    prompt, padding = build_prompt(c["task"], c["prompt_length"])
    options = {"num_ctx": c["num_ctx"], "num_predict": c["num_predict"],
               "temperature": TEMPERATURE}

    with ResourceMonitor(interval=0.5) as mon:
        start = time.perf_counter()
        res = run_agent(prompt, model=model, options=options)
        total_time = time.perf_counter() - start

    success = res.finished and answer_correct(res.answer, c["expected"])
    strict = success and tools_as_intended(c["task_type"], res.tool_call_log,
                                           c["expected"], c["expected_tool"])
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model, "task_type": c["task_type"], "prompt_tokens": res.input_tokens,
        "num_ctx": c["num_ctx"], "max_steps": MAX_STEPS, "concurrent_requests": CONCURRENCY,
        "cold_start": cold_start, "steps": res.steps, "tool_calls": res.tool_calls,
        "output_tokens": res.output_tokens, "success": success, "success_strict": strict,
        "total_time_s": total_time, "tokens_per_s": res.tokens_per_s,
        **monitor_columns(mon.summary()),
        "background_cpu_percent": bg_cpu, "background_ram_free_mb": bg_ram_free,
        "valid": idle, "task_text": c["task"], "final_answer": res.answer,
        "tool_call_args": json.dumps(res.tool_call_log, ensure_ascii=False),
        "prompt_variant": "default", "num_predict": c["num_predict"],
        "temperature": TEMPERATURE, "prompt_length": c["prompt_length"],
        "padding_words": padding, "combo_key": c["key"],
    }


# ---------------------------------------------------------------- main loop

def setup_logging(experiment: str) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("collect")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(LOG_DIR / f"{experiment}.log", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="experiment_1")
    p.add_argument("--description", help="stored in experiments.description")
    p.add_argument("--notes", help="appended to experiments.notes")
    p.add_argument("--hours", type=float, default=8.0, help="stop after this many hours")
    p.add_argument("--limit", type=int, help="stop after this many runs in this session")
    p.add_argument("--seed", type=int, default=42, help="shuffle seed (keep it for resume)")
    p.add_argument("--model", default=MODEL)
    args = p.parse_args()

    log = setup_logging(args.experiment)
    now = lambda: datetime.now().isoformat(timespec="seconds")  # noqa: E731

    with connect() as conn:
        exp_id = get_or_create_experiment(conn, args.experiment)
        conn.execute("UPDATE experiments SET started_at = COALESCE(started_at, ?) "
                     "WHERE experiment_id = ?", (now(), exp_id))
        if args.description:
            conn.execute("UPDATE experiments SET description = ? WHERE experiment_id = ?",
                         (args.description, exp_id))
        done = {r[0] for r in conn.execute(
            "SELECT combo_key FROM runs WHERE experiment_id = ? AND combo_key IS NOT NULL",
            (exp_id,))}

    grid = build_grid(args.seed)
    todo = [c for c in grid if c["key"] not in done]
    log.info(f"experiment={args.experiment} model={args.model} grid={len(grid)} "
             f"done={len(done)} todo={len(todo)} hours={args.hours} limit={args.limit}")

    deadline = time.monotonic() + args.hours * 3600
    n_ok = errors = 0
    reason = "grid done"
    prevent_sleep(True)
    try:
        for c in todo:
            if time.monotonic() >= deadline:
                reason = "time limit"
                break
            if args.limit is not None and n_ok >= args.limit:
                reason = "run limit"
                break
            try:
                row = run_combo(c, args.model)
            except Exception as e:  # keep collecting; the combination is retried on resume
                errors += 1
                log.error(f"{c['key']}: {type(e).__name__}: {e}")
                if errors >= MAX_CONSECUTIVE_ERRORS:
                    reason = f"{errors} consecutive errors"
                    break
                continue
            errors = 0
            with connect() as conn:
                row["experiment_id"] = exp_id
                run_id = insert_run(conn, row)
            n_ok += 1
            log.info(f"[{len(done) + n_ok}/{len(grid)}] run {run_id} {c['key']} "
                     f"strict={int(row['success_strict'])} valid={int(row['valid'])} "
                     f"cold={int(row['cold_start'])} {row['total_time_s']:.1f}s")
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        prevent_sleep(False)
        complete = len(done) + n_ok >= len(grid)
        summary = (f"{now()} session: {n_ok} runs, stopped ({reason}), "
                   f"{len(done) + n_ok}/{len(grid)} done")
        if args.notes:
            summary += f"; {args.notes}"
        with connect() as conn:
            conn.execute(
                "UPDATE experiments SET notes = COALESCE(notes || char(10), '') || ?, "
                "finished_at = CASE WHEN ? THEN ? ELSE finished_at END "
                "WHERE experiment_id = ?", (summary, complete, now(), exp_id))
        log.info(summary)


if __name__ == "__main__":
    main()
