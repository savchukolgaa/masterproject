"""Model comparison and recommendation from the measured snapshot rows (no predictions).

`compare` aggregates the runs per model. `recommend` keeps the models that meet the
constraints and ranks them by strict success per second. RAM and time limits are checked
against the 90th percentile (a model fits when it fits in most runs).
"""

from typing import Mapping

import pandas as pd

from predictor.predict import InvalidInput
from predictor.store import ModelStore
from predictor.validation import issue

CONSTRAINTS = ["max_ram_mb", "max_time_s", "min_strict_success"]
# constraint -> (row field, stat, comparison)
_CHECKS = {"max_ram_mb": ("ram_mb", "p90", "le"),
           "max_time_s": ("time_s", "p90", "le"),
           "min_strict_success": ("strict_success", None, "ge")}


def _runs(store: ModelStore, task_type: str | None) -> pd.DataFrame:
    if store.runs is None:
        raise ValueError("the store has no snapshot rows; load it with load_store")
    if task_type is None:
        return store.runs
    allowed = store.metadata["training_ranges"]["task_type"]["values"]
    if not isinstance(task_type, str) or task_type not in allowed:
        raise InvalidInput([issue("unknown_value", "task_type",
                                  f"task_type={task_type!r} is not in the training data "
                                  f"({', '.join(allowed)})")])
    return store.runs[store.runs["task_type"] == task_type]


def _stats(series: pd.Series) -> dict:
    return {"median": float(series.median()), "p90": float(series.quantile(0.9))}


def compare(store: ModelStore, task_type: str | None = None) -> list[dict]:
    """One row per measured model, sorted by success per second (best first)."""
    runs = _runs(store, task_type)
    sizes = store.metadata["features"]["model_size_b"]
    rows = []
    for model, g in runs.groupby("model"):
        time_s = _stats(g["total_time_s"])
        rate = float(g["success_strict"].mean())
        rows.append({
            "model": model,
            "model_size_b": float(sizes[model]),
            "n": int(len(g)),
            "strict_success": rate,
            "time_s": time_s,
            "ram_mb": _stats(g["ollama_ram_peak_mb"]),
            "gpu_mem_mb": _stats(g["gpu_mem_peak_mb"]),
            "cpu_mean": _stats(g["cpu_mean"]),
            "success_per_s": rate / time_s["median"] if time_s["median"] > 0 else 0.0,
        })
    return sorted(rows, key=lambda r: r["success_per_s"], reverse=True)


def _check_constraints(constraints: Mapping) -> dict:
    errors = []
    clean = {}
    for name in CONSTRAINTS:
        value = constraints.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(issue("wrong_type", name, f"{name} must be a number"))
        elif name == "min_strict_success" and not 0 <= value <= 1:
            errors.append(issue("out_of_range", name, f"{name}={value} must be in [0, 1]"))
        elif name != "min_strict_success" and value <= 0:
            errors.append(issue("out_of_range", name, f"{name}={value} must be positive"))
        else:
            clean[name] = float(value)
    if errors:
        raise InvalidInput(errors)
    return clean


def recommend(store: ModelStore, max_ram_mb: float | None = None,
              max_time_s: float | None = None, min_strict_success: float | None = None,
              task_type: str | None = None) -> dict:
    """Models meeting all given constraints, ranked by success per second.

    An empty `recommended` list is a valid answer; `excluded` then says which constraint
    each model failed.
    """
    constraints = _check_constraints({"max_ram_mb": max_ram_mb, "max_time_s": max_time_s,
                                      "min_strict_success": min_strict_success})
    recommended, excluded = [], []
    for row in compare(store, task_type):
        failed = []
        for name, limit in constraints.items():
            field, stat, op = _CHECKS[name]
            value = row[field][stat] if stat else row[field]
            if (op == "le" and value > limit) or (op == "ge" and value < limit):
                failed.append(name)
        if failed:
            excluded.append({"model": row["model"], "failed": failed})
        else:
            recommended.append(row)
    return {"recommended": recommended, "excluded": excluded,
            "constraints": {**constraints, "task_type": task_type}}
