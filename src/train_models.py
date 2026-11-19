"""Train the prediction models from an aggregated snapshot.

Usage: python src/train_models.py [--snapshot data_snapshots/experiment_2_snapshot.csv]
                                  [--out models] [--exclude-num-ctx 512]

For each target (total_time_s, ollama_ram_peak_mb, gpu_mem_peak_mb, cpu_mean) the
script runs the nested grouped CV of the study (src/train2.py, scenario B) for
LinearRegression, RandomForest and XGBoost, picks the algorithm with the highest mean
R2, refits it on all rows with the most common best parameters and saves it.

num_ctx 512 is excluded by default (Ollama truncates the prompt there). Pass
--exclude-num-ctx "" to keep every row; that reproduces the study metrics.

Writes:
  <out>/<target>.joblib   sklearn Pipeline (one-hot + model), input = feature columns
  <out>/metadata.json     snapshot info, features, training ranges, metrics, versions
"""

import argparse
import copy
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from train import SEED, make_models
from train2 import CATEGORICAL_B, GRIDS, INNER_FOLDS, MODEL_SIZE_B, NUMERIC_B, OUTER_FOLDS, \
    grouped_cv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT = ROOT / "data_snapshots" / "experiment_2_snapshot.csv"
DEFAULT_OUT = ROOT / "models"
DEFAULT_EXCLUDE_NUM_CTX = "512"

TARGETS = ["total_time_s", "ollama_ram_peak_mb", "gpu_mem_peak_mb", "cpu_mean"]
RANGE_ONLY_TARGETS = {"cpu_mean"}  # too weak to show as a point prediction (R2 ~ 0.18)
FEATURES = CATEGORICAL_B + NUMERIC_B


def parse_num_ctx(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v.strip()]


def load_snapshot(path: Path, exclude_num_ctx: list[int]) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    unknown = set(df["model"]) - set(MODEL_SIZE_B)
    if unknown:
        raise ValueError(f"no model_size_b for models: {sorted(unknown)}")
    df = df[~df["num_ctx"].isin(exclude_num_ctx)].reset_index(drop=True)
    df["model_size_b"] = df["model"].map(MODEL_SIZE_B)
    df["cold_start"] = df["cold_start"].astype(int)
    return df


def select_and_fit(df: pd.DataFrame, target: str) -> tuple[object, dict]:
    """Grouped CV of every algorithm, then refit of the best one on all rows."""
    sub = df[df[target].notna()].reset_index(drop=True)
    X, y, groups = sub[FEATURES], sub[target], sub["group_key"]
    candidates = {}
    for name, pipe in make_models(CATEGORICAL_B, NUMERIC_B).items():
        folds, _, params = grouped_cv(pipe, name, X, y, groups)
        candidates[name] = {
            **{m: float(folds[m].mean()) for m in ("r2", "mae", "rmse")},
            **{f"{m}_std": float(folds[m].std()) for m in ("r2", "mae", "rmse")},
            "params": json.loads(params),
        }
        print(f"  {target:20} {name:17} R2 {candidates[name]['r2']:.3f} ± "
              f"{candidates[name]['r2_std']:.3f}  MAE {candidates[name]['mae']:.3f}")
    best = max(candidates, key=lambda n: candidates[n]["r2"])
    pipe = make_models(CATEGORICAL_B, NUMERIC_B)[best]
    pipe.set_params(**{f"model__{k}": v for k, v in candidates[best]["params"].items()})
    pipe.fit(X, y)
    info = {
        "algorithm": best,
        "params": candidates[best]["params"],
        "cv": {k: v for k, v in candidates[best].items() if k != "params"},
        "candidates": candidates,
        "n_rows": int(len(sub)),
        "range_only": target in RANGE_ONLY_TARGETS,
    }
    return pipe, info


def training_ranges(df: pd.DataFrame) -> dict:
    ranges = {c: {"values": sorted(df[c].unique().tolist())} for c in CATEGORICAL_B}
    for c in NUMERIC_B:
        values = sorted(df[c].unique().tolist())
        ranges[c] = {"min": values[0], "max": values[-1], "values": values}
    return ranges


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_metadata(snapshot: Path, df: pd.DataFrame, exclude_num_ctx: list[int],
                   targets: dict) -> dict:
    return {
        "snapshot": {"file": snapshot.name, "sha256": sha256(snapshot),
                     "rows_used": int(len(df)), "groups_used": int(df["group_key"].nunique()),
                     "excluded_num_ctx": exclude_num_ctx},
        "features": {"categorical": CATEGORICAL_B, "numeric": NUMERIC_B,
                     "model_size_b": MODEL_SIZE_B},
        "training_ranges": training_ranges(df),
        "validation": {"scheme": "nested grouped CV by group_key", "outer_folds": OUTER_FOLDS,
                       "inner_folds": INNER_FOLDS, "grids": copy.deepcopy(GRIDS),
                       "selection": "max mean R2"},
        "targets": targets,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "joblib": joblib.__version__},
        "seed": SEED,
    }


def train(snapshot: Path, out: Path, exclude_num_ctx: list[int]) -> dict:
    df = load_snapshot(snapshot, exclude_num_ctx)
    print(f"rows {len(df)}, groups {df['group_key'].nunique()}, "
          f"excluded num_ctx {exclude_num_ctx or 'none'}")
    out.mkdir(parents=True, exist_ok=True)
    targets = {}
    for target in TARGETS:
        pipe, info = select_and_fit(df, target)
        joblib.dump(pipe, out / f"{target}.joblib", compress=3)
        targets[target] = {"file": f"{target}.joblib", **info}
    meta = build_metadata(snapshot, df, exclude_num_ctx, targets)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--exclude-num-ctx", default=DEFAULT_EXCLUDE_NUM_CTX,
                   help='comma-separated num_ctx values to drop; "" keeps all rows')
    args = p.parse_args()
    meta = train(args.snapshot.resolve(), args.out.resolve(), parse_num_ctx(args.exclude_num_ctx))
    for target, info in meta["targets"].items():
        print(f"{target:20} {info['algorithm']:17} R2 {info['cv']['r2']:.3f}")
    print(f"saved models and metadata.json to {args.out}")


if __name__ == "__main__":
    main()
