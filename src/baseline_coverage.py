"""Naive baseline and error-band coverage for the app models (issue #43).

Usage: python src/baseline_coverage.py [--snapshot data_snapshots/experiment_2_snapshot.csv]
                                       [--models models] [--out results/exports/baseline_coverage.csv]

A1, baseline: predict the training-fold mean per (model, task_type). It is evaluated with
the same nested grouped CV and the same rows as src/train_models.py (snapshot without the
num_ctx values excluded in models/metadata.json), so its MAE and R2 compare directly with
the app models' CV metrics.

A2, coverage: for each target, the app algorithm (from models/metadata.json) is re-run
through the same grouped CV to get out-of-fold predictions. Coverage is the share of
actual values inside prediction +- CV MAE (lower bound clipped at 0), which is the band
src/predictor/predict.py shows. The 80 % and 90 % half-widths are the quantiles of
|actual - prediction| out of fold: a band of that width would cover that share of runs.

Read-only on models/ and the snapshot. No Ollama.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from train import make_models
from train2 import CATEGORICAL_B, NUMERIC_B, grouped_cv
from train_models import FEATURES, TARGETS, load_snapshot

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT = ROOT / "data_snapshots" / "experiment_2_snapshot.csv"
DEFAULT_MODELS = ROOT / "models"
DEFAULT_OUT = ROOT / "results" / "exports" / "baseline_coverage.csv"
BASELINE_KEYS = ["model", "task_type"]
QUANTILES = (0.8, 0.9)


class GroupMeanRegressor(BaseEstimator, RegressorMixin):
    """Predicts the training mean of y for each combination of `keys`.

    Unseen combinations get the overall training mean.
    """

    def __init__(self, keys=("model", "task_type")):
        self.keys = keys

    def fit(self, X, y):
        keys = list(self.keys)
        frame = X[keys].copy()
        frame["_y"] = np.asarray(y, dtype=float)
        self.means_ = frame.groupby(keys)["_y"].mean()
        self.overall_ = float(frame["_y"].mean())
        return self

    def predict(self, X):
        index = pd.MultiIndex.from_frame(X[list(self.keys)])
        return self.means_.reindex(index).fillna(self.overall_).to_numpy()


def coverage(y: np.ndarray, pred: np.ndarray, mae: float) -> float:
    """Share of y inside [max(0, pred - mae), pred + mae]."""
    low = np.maximum(0.0, pred - mae)
    return float(np.mean((y >= low) & (y <= pred + mae)))


def evaluate(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        sub = df[df[target].notna()].reset_index(drop=True)
        X, y, groups = sub[FEATURES], sub[target], sub["group_key"]
        info = metadata["targets"][target]
        algorithm, app_mae = info["algorithm"], float(info["cv"]["mae"])

        base_folds, _, _ = grouped_cv(GroupMeanRegressor(tuple(BASELINE_KEYS)), "Baseline",
                                      X, y, groups)
        app_pipe = make_models(CATEGORICAL_B, NUMERIC_B)[algorithm]
        app_folds, oof, _ = grouped_cv(app_pipe, algorithm, X, y, groups)

        resid = np.abs(y.to_numpy() - oof.to_numpy())
        row = {
            "target": target, "n_rows": len(sub), "app_algorithm": algorithm,
            "baseline_mae": base_folds["mae"].mean(), "baseline_mae_std": base_folds["mae"].std(),
            "baseline_r2": base_folds["r2"].mean(), "baseline_r2_std": base_folds["r2"].std(),
            "app_mae": app_folds["mae"].mean(), "app_r2": app_folds["r2"].mean(),
            "metadata_mae": app_mae, "metadata_r2": float(info["cv"]["r2"]),
            "mae_reduction_pct": 100 * (1 - app_folds["mae"].mean() / base_folds["mae"].mean()),
            "band_coverage": coverage(y.to_numpy(), oof.to_numpy(), app_mae),
        }
        for q in QUANTILES:
            row[f"halfwidth_p{int(q * 100)}"] = float(np.quantile(resid, q))
        rows.append(row)
        print(f"{target:20} baseline R2 {row['baseline_r2']:.3f} MAE {row['baseline_mae']:.2f} | "
              f"{algorithm} R2 {row['app_r2']:.3f} MAE {row['app_mae']:.2f} | "
              f"band ±{app_mae:.2f} covers {row['band_coverage']:.1%} | "
              f"80% ±{row['halfwidth_p80']:.2f}, 90% ±{row['halfwidth_p90']:.2f}")
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    p.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    metadata = json.loads((args.models / "metadata.json").read_text(encoding="utf-8"))
    df = load_snapshot(args.snapshot, metadata["snapshot"]["excluded_num_ctx"])
    print(f"rows {len(df)}, groups {df['group_key'].nunique()}")
    result = evaluate(df, metadata)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
