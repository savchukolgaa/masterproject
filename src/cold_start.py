"""Cold-start series: the model is unloaded before every run.

Usage (run separately, only when needed):
  python src/cold_start.py [--experiment cold_start_1] [--runs-per-ctx 10]

For each num_ctx (1024, 2048, 4096) the script runs --runs-per-ctx tasks. Before each
run it unloads granite4.1:3b (`ollama stop`) and waits until Ollama no longer lists
it, so every run includes the full model load. Tasks cycle through the task types and
phrasings. Settings: 256 tokens per response, short prompt, temperature 0.7. Resume,
logging, the stop file and the idle wait work as in collect.py.
"""

import argparse

from agent import MODEL
from collect import NUM_CTX, make_combo, run_session
from tasks import TASKS


def build_schedule(runs_per_ctx: int) -> list[dict]:
    types = list(TASKS)
    schedule = []
    for ctx in NUM_CTX:
        for i in range(runs_per_ctx):
            task_type = types[i % len(types)]
            idx = (i // len(types)) % len(TASKS[task_type])
            schedule.append(make_combo(task_type, idx, ctx, 256, "short",
                                       key=f"cold|ctx{ctx}|{i}", unload_first=True))
    return schedule


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="cold_start_1")
    p.add_argument("--runs-per-ctx", type=int, default=10)
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--model", default=MODEL)
    args = p.parse_args()
    run_session(args.experiment, build_schedule(args.runs_per_ctx), args.model, args.hours,
                None, "Cold-start series: model unloaded before every run", None)


if __name__ == "__main__":
    main()
