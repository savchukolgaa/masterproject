"""experiment_2: data collection with more variation (models, concurrency, context).

Usage:
  python src/collect2.py --estimate [--passes 6]
  python src/collect2.py [--experiment experiment_2] [--passes 6] [--hours 8] [--limit N]
  python src/collect2.py --dry 10 --experiment dry_run_2
  python src/collect2.py --status [--experiment experiment_2]
Detached: powershell -ExecutionPolicy Bypass -File src\\start_collection.ps1
            -Script collect2.py -Experiment experiment_2 -Hours 8

Factors:
  model: lfm3:1.7b-q4_K_M (think=False), granite4.1:3b, granite4.1:8b
         (final set from model_screening, see docs/model_selection.md)
  concurrent_requests: 1, 2, 4   (requests started together; Ollama runs 1 slot, so
                                   concurrent requests queue on the server)
  num_ctx: 512, 2048, 8192   (num_ctx_effective stores the context Ollama actually loaded;
                              some models, e.g. qwen3.5, have a higher minimum)
  task_type: a, b, c
  prompt_length: short, medium (150 words), long (500 words) of neutral padding
Fixed: temperature 0.7, num_predict 512 (not a factor), max 5 agent steps.

One group = one grid combination: `concurrent_requests` requests of the same task type
and prompt length, each with a different phrasing. Every request is stored as its own
row (group_key, request_index, start_offset_s, its own time, tokens and Ollama
timings). Resource metrics are sampled for the whole group and copied to each row.

Order: passes. A pass runs each model's 81 combinations once. granite4.1:8b runs only
in every third pass (about one third of the small models' groups). Within a pass the
groups are blocked by (model, num_ctx). The groups are shuffled inside each block, and
the block order is random for every pass. Models other than the current one are
unloaded, so only one model is in memory.

Before each group: wait up to 30 s for corrected background CPU < 15 % (valid), then
record system RAM used and Ollama RAM at the start. cold_start = Ollama reported a
model load (load_duration > 1 s) for a request in the group.
Resume, the log file, the stop file, the time limit and sleep blocking work as in
collect.py.
"""

import argparse
import itertools
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import ollama
import psutil

from agent import MAX_STEPS, run_agent
from collect import (IDLE_CPU_THRESHOLD, IDLE_TIMEOUT, PADDING_WORDS, build_prompt,
                     experiment_summary, running_pid, run_session, unload)
from db import monitor_columns
from monitor import ResourceMonitor, ollama_ram_now, wait_for_idle_corrected
from run_agent_tasks import answer_correct, tools_as_intended
from tasks import TASKS

MODELS = [  # every = run in passes 1, 1+every, 1+2*every, ...
    {"model": "lfm3:1.7b-q4_K_M", "think": False, "every": 1},
    {"model": "granite4.1:3b", "think": None, "every": 1},
    {"model": "granite4.1:8b", "think": None, "every": 3},
]
CONCURRENCY = [1, 2, 4]
NUM_CTX = [512, 2048, 8192]
NUM_PREDICT = 512
TEMPERATURE = 0.7
DEFAULT_PASSES = 6
COLD_LOAD_S = 1.0  # a request with Ollama load_duration above this counts as a cold start

# Rough mean time per request (s) for the estimate. granite4.1:3b: experiment_1.
# granite4.1:8b (~3.6x): ratio from dry_run_2. lfm3:1.7b (~1.65x): warm time per request
# relative to granite4.1:3b in dry_run_3 (12.1 s vs 7.3 s). lfm3 writes long answers
# (about 5x the output tokens) at num_predict 512, so it is slower here than in screening.
EST_REQUEST_S = {"lfm3:1.7b-q4_K_M": 13.6, "granite4.1:3b": 8.2, "granite4.1:8b": 29.5}
EST_GROUP_OVERHEAD_S = 3.0   # background check and bookkeeping per group
EST_BLOCK_RELOAD_S = 15.0    # model or num_ctx change at the start of a block


def models_in_pass(p: int) -> list[dict]:
    return [m for m in MODELS if (p - 1) % m["every"] == 0]


def build_schedule(seed: int, passes: int) -> list[dict]:
    rng = random.Random(seed)
    schedule = []
    for p in range(1, passes + 1):
        blocks = [(m, ctx) for m in models_in_pass(p) for ctx in NUM_CTX]
        rng.shuffle(blocks)
        block_order = ";".join(f"{m['model']}@{ctx}" for m, ctx in blocks)
        for m, ctx in blocks:
            groups = []
            for task_type, conc, length in itertools.product(TASKS, CONCURRENCY, PADDING_WORDS):
                n = len(TASKS[task_type])
                requests = [TASKS[task_type][(p - 1 + k) % n] for k in range(conc)]
                groups.append({
                    "key": f"{m['model']}|{task_type}|p{p}|ctx{ctx}|c{conc}|{length}",
                    "model": m["model"], "think": m["think"], "task_type": task_type,
                    "num_ctx": ctx, "concurrency": conc, "prompt_length": length,
                    "requests": requests, "pass_number": p, "block_order": block_order,
                })
            rng.shuffle(groups)
            schedule.extend(groups)
    return schedule


def unload_other_models(model: str) -> None:
    for m in ollama.ps().models:
        if m.model != model:
            unload(m.model)


def run_group(c: dict, model: str) -> list[dict]:
    unload_other_models(model)
    bg = wait_for_idle_corrected(IDLE_CPU_THRESHOLD, IDLE_TIMEOUT)
    system_ram_start = psutil.virtual_memory().used / 2**20
    ollama_ram_start = ollama_ram_now()
    options = {"num_ctx": c["num_ctx"], "num_predict": NUM_PREDICT, "temperature": TEMPERATURE}
    prompts = [build_prompt(task, c["prompt_length"]) for task, _, _ in c["requests"]]

    with ResourceMonitor(interval=0.5) as mon:
        t0 = time.perf_counter()

        def one(k: int):
            start = time.perf_counter() - t0
            res = run_agent(prompts[k][0], model=model, think=c["think"], options=options)
            return k, start, time.perf_counter() - t0 - start, res

        with ThreadPoolExecutor(max_workers=c["concurrency"]) as pool:
            results = list(pool.map(one, range(c["concurrency"])))
        group_wall = time.perf_counter() - t0
    # Cold start = Ollama reported a real model load for a request in this group. A
    # pre-check against `ollama ps` is unreliable: some models (qwen3.5) are loaded with
    # a larger context than requested, so the check would always say "not loaded".
    cold_start = any(res.load_duration_s > COLD_LOAD_S for _, _, _, res in results)
    effective_ctx = next((getattr(m, "context_length", None) for m in ollama.ps().models
                          if m.model == model), None)
    shared = {
        **monitor_columns(mon.summary()),
        "background_cpu_percent": bg["raw"], "background_cpu_corrected": bg["corrected"],
        "background_ram_free_mb": bg["free_mb"], "valid": bg["idle"],
        "system_ram_start_mb": system_ram_start, "ollama_ram_start_mb": ollama_ram_start,
    }

    rows = []
    for k, start, elapsed, res in results:
        task, expected, tool = c["requests"][k]
        success = res.finished and answer_correct(res.answer, expected)
        strict = success and tools_as_intended(c["task_type"], res.tool_call_log, expected, tool)
        rows.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": model, "task_type": c["task_type"], "prompt_tokens": res.input_tokens,
            "num_ctx": c["num_ctx"], "max_steps": MAX_STEPS,
            "concurrent_requests": c["concurrency"], "cold_start": cold_start,
            "steps": res.steps, "tool_calls": res.tool_calls, "output_tokens": res.output_tokens,
            "success": success, "success_strict": strict, "total_time_s": elapsed,
            "tokens_per_s": res.tokens_per_s, **shared,
            "task_text": task, "final_answer": res.answer,
            "tool_call_args": json.dumps(res.tool_call_log, ensure_ascii=False),
            "prompt_variant": "default", "num_predict": NUM_PREDICT,
            "temperature": TEMPERATURE, "prompt_length": c["prompt_length"],
            "padding_words": prompts[k][1], "combo_key": c["key"],
            "pass_number": c["pass_number"], "block_order": c["block_order"],
            "group_key": c["key"], "request_index": k, "start_offset_s": start,
            "group_wall_s": group_wall, "load_duration_s": res.load_duration_s,
            "prompt_eval_duration_s": res.prompt_eval_duration_s,
            "eval_duration_s": res.eval_duration_s,
            "think": None if c["think"] is None else int(c["think"]),
            "num_ctx_effective": effective_ctx,
        })
    return rows


def estimate(passes: int) -> None:
    schedule = build_schedule(42, passes)
    print(f"Passes: {passes} (granite4.1:8b in passes "
          f"{[p for p in range(1, passes + 1) if (p - 1) % 3 == 0]})")
    print(f"{'model':20}{'groups':>8}{'requests':>10}{'est. hours':>12}")
    total_s = 0.0
    for m in MODELS:
        groups = [g for g in schedule if g["model"] == m["model"]]
        requests = sum(g["concurrency"] for g in groups)
        blocks = len({(g["pass_number"], g["num_ctx"]) for g in groups})
        # Ollama has 1 slot, so a group takes about concurrency x request time.
        secs = (requests * EST_REQUEST_S[m["model"]] + len(groups) * EST_GROUP_OVERHEAD_S
                + blocks * EST_BLOCK_RELOAD_S)
        total_s += secs
        print(f"{m['model']:20}{len(groups):>8}{requests:>10}{secs / 3600:>12.1f}")
    print(f"{'total':20}{len(schedule):>8}{sum(g['concurrency'] for g in schedule):>10}"
          f"{total_s / 3600:>12.1f}")
    print(f"= about {total_s / 3600 / 8:.1f} nights of 8 h")


def dry_sample(schedule: list[dict], n: int) -> list[dict]:
    """n groups that cover every level of every factor, ordered to limit reloads."""
    for seed in range(1000):
        pick = random.Random(seed).sample(schedule, n)
        covered = all(len({g[f] for g in pick}) == len(levels) for f, levels in (
            ("model", MODELS), ("concurrency", CONCURRENCY), ("num_ctx", NUM_CTX),
            ("task_type", TASKS), ("prompt_length", PADDING_WORDS)))
        if covered:
            return sorted(pick, key=lambda g: (g["model"], g["num_ctx"]))
    raise RuntimeError("no covering sample found")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="experiment_2")
    p.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--limit", type=int, help="stop after this many groups in this session")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--description")
    p.add_argument("--notes")
    p.add_argument("--estimate", action="store_true", help="print run count and time estimate")
    p.add_argument("--dry", type=int, metavar="N", help="run N groups covering all factor levels")
    p.add_argument("--status", action="store_true")
    args = p.parse_args()

    if args.estimate:
        estimate(args.passes)
        return
    schedule = build_schedule(args.seed, args.passes)
    if args.status:
        pid = running_pid(args.experiment)
        print(f"running: {'yes, pid ' + str(pid) if pid else 'no'}; groups total {len(schedule)}")
        print(experiment_summary(args.experiment))
        return
    if args.dry:
        schedule = dry_sample(schedule, args.dry)
    description = args.description or (
        "experiment_2: model x concurrent_requests x num_ctx x task_type x prompt_length, "
        f"{args.passes} passes, granite4.1:8b in every third pass, num_predict {NUM_PREDICT}")
    run_session(args.experiment, schedule, MODELS[0]["model"], args.hours, args.limit,
                description, args.notes, runner=run_group)


if __name__ == "__main__":
    main()
