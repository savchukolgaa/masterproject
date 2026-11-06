"""Data collection over a parameter grid, meant to run overnight.

Usage:
  python src/collect.py [--experiment experiment_1] [--hours 8] [--limit N]
                        [--description TEXT] [--notes TEXT] [--seed 42]
  python src/collect.py --status [--experiment experiment_1]

Overnight, start it detached with src/start_collection.ps1 and stop it with
src/stop_collection.ps1 (see README).

Grid: task type (a, b, c) x num_ctx (1024, 2048, 4096) x max response tokens
(128, 256, 512) x prompt length (short, medium = 150 words, long = 500 words of
neutral padding) = 81 combinations.

Order: the collection runs in passes. One pass runs all 81 combinations once, using
one phrasing per task type (pass p uses phrasing p-1). Ten passes therefore cover all
10 phrasings (810 runs). Within a pass the runs are grouped into one block per num_ctx.
Runs are shuffled inside each block and the block order is random for every pass, so
the model is reloaded (cold start) only when the block changes. Each run stores
pass_number and block_order.

Model granite4.1:3b, temperature 0.7, concurrency 1.

Before each run the script waits up to 30 s for the corrected background CPU
(system CPU minus Ollama, this project's Python processes and Claude Code) to drop
below 15 %. It stores the raw value (background_cpu_percent), the corrected value
(background_cpu_corrected), free RAM and cold_start. valid = corrected < 15 %.

Restarting with the same experiment name resumes: completed combinations (combo_key)
are skipped. Progress is logged to results/logs/<experiment>.log. A session stops after
--hours, when the grid is done, or when results/logs/<experiment>.stop appears (the
current run finishes first). Windows idle sleep is blocked while running.
"""

import argparse
import ctypes
import itertools
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import ollama
import psutil

from agent import MAX_STEPS, MODEL, run_agent
from db import connect, get_or_create_experiment, insert_run, model_is_loaded, monitor_columns
from monitor import ResourceMonitor, wait_for_idle_corrected
from run_agent_tasks import answer_correct, tools_as_intended
from tasks import TASKS

NUM_CTX = [1024, 2048, 4096]
NUM_PREDICT = [128, 256, 512]
PADDING_WORDS = {"short": 0, "medium": 150, "long": 500}
N_PASSES = max(len(p) for p in TASKS.values())  # 10: one pass per phrasing
TEMPERATURE = 0.7
CONCURRENCY = 1
IDLE_CPU_THRESHOLD = 15.0
IDLE_TIMEOUT = 30.0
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


def make_combo(task_type: str, idx: int, num_ctx: int, num_predict: int,
               prompt_length: str, key: str, **extra) -> dict:
    task, expected, tool = TASKS[task_type][idx]
    return {"key": key, "task_type": task_type, "task": task, "expected": expected,
            "expected_tool": tool, "num_ctx": num_ctx, "num_predict": num_predict,
            "prompt_length": prompt_length, "pass_number": None, "block_order": None,
            **extra}


def build_schedule(seed: int) -> list[dict]:
    """All passes in order. Deterministic for a given seed, so resume keeps the order."""
    schedule = []
    rng = random.Random(seed)  # one generator for all passes, drawn in a fixed order
    for p in range(1, N_PASSES + 1):
        blocks = NUM_CTX[:]
        rng.shuffle(blocks)
        block_order = ",".join(map(str, blocks))
        for ctx in blocks:
            block = []
            for task_type, n_pred, length in itertools.product(TASKS, NUM_PREDICT, PADDING_WORDS):
                idx = (p - 1) % len(TASKS[task_type])
                key = f"{task_type}|{idx}|ctx{ctx}|np{n_pred}|{length}"
                block.append(make_combo(task_type, idx, ctx, n_pred, length, key,
                                        pass_number=p, block_order=block_order))
            rng.shuffle(block)
            schedule.extend(block)
    return schedule


# ---------------------------------------------------------------- Windows sleep

_ES_CONTINUOUS, _ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def prevent_sleep(on: bool) -> None:
    """Block (or allow again) idle sleep on Windows. Lid-close and power-button
    actions are not affected."""
    if sys.platform == "win32":
        flags = _ES_CONTINUOUS | (_ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


# ---------------------------------------------------------------- one run

def unload(model: str, timeout: float = 30.0) -> None:
    """Unload the model from Ollama and wait until it is no longer listed."""
    subprocess.run(["ollama", "stop", model], capture_output=True, timeout=30)
    deadline = time.monotonic() + timeout
    while any(m.model == model for m in ollama.ps().models):
        if time.monotonic() > deadline:
            raise RuntimeError(f"{model} still loaded after {timeout:.0f} s")
        time.sleep(0.5)


def run_combo(c: dict, model: str) -> dict:
    if c.get("unload_first"):  # cold-start series
        unload(model)
    bg = wait_for_idle_corrected(IDLE_CPU_THRESHOLD, IDLE_TIMEOUT)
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
        "background_cpu_percent": bg["raw"], "background_cpu_corrected": bg["corrected"],
        "background_ram_free_mb": bg["free_mb"], "valid": bg["idle"],
        "task_text": c["task"], "final_answer": res.answer,
        "tool_call_args": json.dumps(res.tool_call_log, ensure_ascii=False),
        "prompt_variant": "default", "num_predict": c["num_predict"],
        "temperature": TEMPERATURE, "prompt_length": c["prompt_length"],
        "padding_words": padding, "combo_key": c["key"],
        "pass_number": c["pass_number"], "block_order": c["block_order"],
    }


# ---------------------------------------------------------------- helpers

def setup_logging(experiment: str, log_name: str | None = None) -> logging.Logger:
    """Log to results/logs/<log_name or experiment>.log (and the console if present)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    name = log_name or experiment
    log = logging.getLogger(f"collect.{name}")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")]
    if sys.stderr is not None:  # pythonw.exe (detached) has no console
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def experiment_summary(experiment: str) -> str:
    with connect() as conn:
        rows = conn.execute(
            """SELECT r.task_type, COUNT(*), SUM(r.valid) FROM runs r
               JOIN experiments e USING (experiment_id) WHERE e.name = ?
               GROUP BY r.task_type ORDER BY r.task_type""", (experiment,)).fetchall()
    total = sum(r[1] for r in rows)
    valid = sum(r[2] or 0 for r in rows)
    per_type = ", ".join(f"{t}={n} (valid {v or 0})" for t, n, v in rows) or "none"
    return f"experiment {experiment}: {total} runs, {valid} valid; per task type: {per_type}"


def running_pid(experiment: str) -> int | None:
    pid_file = LOG_DIR / f"{experiment}.pid"
    try:
        pid = int(pid_file.read_text())
    except (OSError, ValueError):
        return None
    if psutil.pid_exists(pid):
        try:
            # matches collect.py and collect2.py
            if re.search(r"collect\d*\.py", " ".join(psutil.Process(pid).cmdline())):
                return pid
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return None


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- session

def run_session(experiment: str, schedule: list[dict], model: str, hours: float,
                limit: int | None, description: str | None, notes: str | None,
                runner=None, log_name: str | None = None,
                on_finish=None) -> None:
    """Run the schedule items not yet saved. `runner(item, model)` returns one row
    (dict) or several rows (list); all rows of one item are saved together.
    An item may set its own "model". `limit` counts items, not rows.
    Every row gets a `session_id` (<log name>-<8 hex chars>), new for each session.
    `log_name` sets the log file (default: the experiment name). `on_finish(log)` is
    called at the very end of the session (e.g. to write a report into the log)."""
    runner = runner or run_combo
    log = setup_logging(experiment, log_name)
    session_id = f"{log_name or experiment}-{uuid.uuid4().hex[:8]}"
    pid = running_pid(experiment)
    if pid:
        log.error(f"already running (pid {pid}); not starting a second session")
        return
    pid_file = LOG_DIR / f"{experiment}.pid"
    stop_file = LOG_DIR / f"{experiment}.stop"
    pid_file.write_text(str(os.getpid()))
    if stop_file.exists():
        stop_file.unlink()
        log.info("removed a stale stop file from an earlier session")

    with connect() as conn:
        exp_id = get_or_create_experiment(conn, experiment)
        conn.execute("UPDATE experiments SET started_at = COALESCE(started_at, ?) "
                     "WHERE experiment_id = ?", (now(), exp_id))
        if description:
            conn.execute("UPDATE experiments SET description = ? WHERE experiment_id = ?",
                         (description, exp_id))
        done = {r[0] for r in conn.execute(
            "SELECT combo_key FROM runs WHERE experiment_id = ? AND combo_key IS NOT NULL",
            (exp_id,))}

    todo = [c for c in schedule if c["key"] not in done]
    log.info(f"start pid={os.getpid()} experiment={experiment} model={model} "
             f"session_id={session_id} "
             f"total={len(schedule)} done={len(schedule) - len(todo)} todo={len(todo)} "
             f"hours={hours} limit={limit}")

    deadline = time.monotonic() + hours * 3600
    n_ok = n_rows = n_valid = errors = 0
    reason = "grid done"
    prevent_sleep(True)
    try:
        for c in todo:
            if stop_file.exists():
                reason = "stop requested"
                break
            if time.monotonic() >= deadline:
                reason = "time limit"
                break
            if limit is not None and n_ok >= limit:
                reason = "run limit"
                break
            try:
                result = runner(c, c.get("model", model))
            except Exception as e:  # keep collecting; the combination is retried on resume
                errors += 1
                log.error(f"{c['key']}: {type(e).__name__}: {e}")
                if errors >= MAX_CONSECUTIVE_ERRORS:
                    reason = f"{errors} consecutive errors"
                    break
                continue
            errors = 0
            rows = result if isinstance(result, list) else [result]
            with connect() as conn:  # one transaction: a group is saved completely or not at all
                run_ids = [insert_run(conn, {**r, "experiment_id": exp_id,
                                             "session_id": session_id}) for r in rows]
            n_ok += 1
            n_rows += len(rows)
            n_valid += sum(int(r["valid"]) for r in rows)
            row = rows[0]
            strict = "".join(str(int(r["success_strict"])) for r in rows)
            wall = row.get("group_wall_s") or row["total_time_s"]
            log.info(f"[{len(schedule) - len(todo) + n_ok}/{len(schedule)}] run {run_ids[0]}"
                     f"{'-' + str(run_ids[-1]) if len(run_ids) > 1 else ''} "
                     f"pass {c['pass_number']} {c['key']} strict={strict} "
                     f"valid={int(row['valid'])} bg={row['background_cpu_corrected']:.0f}%"
                     f"(raw {row['background_cpu_percent']:.0f}%) "
                     f"cold={int(row['cold_start'])} {wall:.1f}s")
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        prevent_sleep(False)
        stop_file.unlink(missing_ok=True)
        pid_file.unlink(missing_ok=True)
        complete = len(schedule) - len(todo) + n_ok >= len(schedule)
        units = f"{n_ok} runs" if n_rows == n_ok else f"{n_ok} groups, {n_rows} rows"
        session = (f"{now()} session {session_id}: {units} ({n_valid} valid rows), stopped ({reason}), "
                   f"{len(schedule) - len(todo) + n_ok}/{len(schedule)} done")
        if notes:
            session += f"; {notes}"
        with connect() as conn:
            conn.execute(
                "UPDATE experiments SET notes = COALESCE(notes || char(10), '') || ?, "
                "finished_at = CASE WHEN ? THEN ? ELSE finished_at END "
                "WHERE experiment_id = ?", (session, complete, now(), exp_id))
        log.info(session)
        log.info(experiment_summary(experiment))
        if on_finish is not None:
            try:
                on_finish(log)
            except Exception as e:  # a report failure must not hide the session result
                log.error(f"end-of-session report failed: {type(e).__name__}: {e}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="experiment_1")
    p.add_argument("--description", help="stored in experiments.description")
    p.add_argument("--notes", help="appended to experiments.notes")
    p.add_argument("--hours", type=float, default=8.0, help="stop after this many hours")
    p.add_argument("--limit", type=int, help="stop after this many runs in this session")
    p.add_argument("--seed", type=int, default=42, help="order seed (keep it for resume)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--status", action="store_true", help="print progress and exit")
    args = p.parse_args()

    schedule = build_schedule(args.seed)
    if args.status:
        pid = running_pid(args.experiment)
        print(f"running: {'yes, pid ' + str(pid) if pid else 'no'}; grid total {len(schedule)}")
        print(experiment_summary(args.experiment))
        return
    run_session(args.experiment, schedule, args.model, args.hours, args.limit,
                args.description, args.notes)


if __name__ == "__main__":
    main()
