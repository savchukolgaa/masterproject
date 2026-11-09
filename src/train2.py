"""ML on experiment_2: predict time and resources from what is known before the run.

Usage: python src/train2.py [--input results/exports/experiment_2_analysis.csv]

Targets (one model each): total_time_s, cpu_mean, ollama_ram_peak_mb, gpu_mem_peak_mb.

Scenarios:
  B   known before the run: model (one-hot), model_size_b (numeric), task_type,
      prompt_length, num_ctx, concurrent_requests, cold_start
  B+  B + pass_number (diagnostic only: checks for drift over a session)

Models: LinearRegression (baseline), RandomForest, XGBoost (small grid search inside
the folds). Validation: 5-fold CV grouped by group_key (outer), 3-fold grouped CV
(inner). Requests of one group share their resource measurements (they are sampled
for the whole group), so grouping keeps one group entirely in train or in test.

Leave-one-model-out (LOMO): for total_time_s and ollama_ram_peak_mb, train on two models
and test on the third. The model is described only by model_size_b here, because the
held-out model's one-hot column is never seen in training.

Writes results/exports/model_metrics_exp2.csv and
results/figures/13_exp2_predicted_vs_actual_B.png.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from train import SEED, make_models, plot_predictions

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "results" / "exports" / "experiment_2_analysis.csv"
METRICS_OUT = ROOT / "results" / "exports" / "model_metrics_exp2.csv"
FIGURE_OUT = ROOT / "results" / "figures" / "13_exp2_predicted_vs_actual_B.png"

TARGETS = ["total_time_s", "cpu_mean", "ollama_ram_peak_mb", "gpu_mem_peak_mb"]
LOMO_TARGETS = ["total_time_s", "ollama_ram_peak_mb"]
MODEL_SIZE_B = {"lfm3:1.7b-q4_K_M": 1.7, "granite4.1:3b": 3.0, "granite4.1:8b": 8.0}
CATEGORICAL_B = ["model", "task_type", "prompt_length"]
NUMERIC_B = ["model_size_b", "num_ctx", "concurrent_requests", "cold_start"]
SCENARIOS = {
    "B": (CATEGORICAL_B, NUMERIC_B),
    "B+": (CATEGORICAL_B, NUMERIC_B + ["pass_number"]),
}
OUTER_FOLDS, INNER_FOLDS = 5, 3
GRIDS = {  # small grids: 4 combinations each
    "RandomForest": {"model__n_estimators": [300], "model__max_depth": [None, 12],
                     "model__min_samples_leaf": [1, 5]},
    "XGBoost": {"model__n_estimators": [300], "model__max_depth": [3, 6],
                "model__learning_rate": [0.05, 0.1]},
}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df = df[df["valid"] == 1].reset_index(drop=True)
    df["model_size_b"] = df["model"].map(MODEL_SIZE_B)
    df["cold_start"] = df["cold_start"].astype(int)
    return df


def metrics(y, pred) -> dict:
    return {"mae": mean_absolute_error(y, pred), "rmse": mean_squared_error(y, pred) ** 0.5,
            "r2": r2_score(y, pred)}


def grouped_cv(pipe, name: str, X: pd.DataFrame, y: pd.Series, groups: pd.Series):
    """Nested grouped CV. Returns per-fold metrics, out-of-fold predictions and the most
    common best parameters."""
    outer = GroupKFold(OUTER_FOLDS, shuffle=True, random_state=SEED)
    folds, params = [], []
    oof = pd.Series(np.nan, index=y.index)
    for tr, te in outer.split(X, y, groups):
        if name in GRIDS:
            inner = GroupKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
            search = GridSearchCV(clone(pipe), GRIDS[name], cv=inner,
                                  scoring="neg_root_mean_squared_error", n_jobs=1)
            search.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
            fitted = search.best_estimator_
            params.append(json.dumps({k.replace("model__", ""): v
                                      for k, v in search.best_params_.items()}, sort_keys=True))
        else:
            fitted = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        pred = fitted.predict(X.iloc[te])
        oof.iloc[te] = pred
        folds.append(metrics(y.iloc[te], pred))
    best = Counter(params).most_common(1)[0][0] if params else "{}"
    return pd.DataFrame(folds), oof, best


def lomo(df: pd.DataFrame, target: str) -> list[dict]:
    """Train on two models, test on the third; model described by size only."""
    cat = ["task_type", "prompt_length"]
    num = NUMERIC_B
    rows = []
    for held_out in MODEL_SIZE_B:
        ok = df[df[target].notna()]
        tr, te = ok[ok["model"] != held_out], ok[ok["model"] == held_out]
        for name, pipe in make_models(cat, num).items():
            if name in GRIDS:  # fixed params (last grid value), no search
                pipe.set_params(**{k: v[-1] for k, v in GRIDS[name].items()})
            fitted = pipe.fit(tr[cat + num], tr[target])
            pred = fitted.predict(te[cat + num])
            rows.append({"scenario": "LOMO", "target": target, "model": name,
                         "held_out": held_out, **metrics(te[target], pred),
                         "actual_mean": te[target].mean(), "pred_mean": float(np.mean(pred))})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = p.parse_args()
    df = load(args.input.resolve())
    print(f"rows {len(df)}, groups {df['group_key'].nunique()}, models {df['model'].nunique()}")

    rows, preds = [], {}
    for scenario, (cat, num) in SCENARIOS.items():
        for target in TARGETS:
            # Rows without a measurement (e.g. a failed nvidia-smi read) are left out.
            sub = df[df[target].notna()].reset_index(drop=True)
            if len(sub) < len(df):
                print(f"  {target}: {len(df) - len(sub)} rows without a value left out")
            X = sub[cat + num]
            for name, pipe in make_models(cat, num).items():
                folds, oof, best = grouped_cv(pipe, name, X, sub[target], sub["group_key"])
                row = {"scenario": scenario, "target": target, "model": name, "held_out": ""}
                for m in ("mae", "rmse", "r2"):
                    row[m] = folds[m].mean()
                    row[f"{m}_std"] = folds[m].std()
                row["params"] = best
                rows.append(row)
                if scenario == "B":
                    full = pd.Series(np.nan, index=df.index)
                    full[df[target].notna().to_numpy()] = oof.to_numpy()
                    preds[(target, name)] = (full, r2_score(sub[target], oof))
                print(f"  {scenario:3} {target:20} {name:17} R2 {row['r2']:.2f} ± "
                      f"{row['r2_std']:.2f}  MAE {row['mae']:.2f}")

    for target in LOMO_TARGETS:
        rows += lomo(df, target)

    out = pd.DataFrame(rows)
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(METRICS_OUT, index=False, encoding="utf-8-sig")
    plot_predictions(preds, df, TARGETS, list(make_models([], []).keys()), FIGURE_OUT)
    print(f"saved {METRICS_OUT.relative_to(ROOT)} and {FIGURE_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
