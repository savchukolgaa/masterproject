"""Train and evaluate models that predict resource usage of an agent run.

Usage:
  python src/train.py
  python src/train.py --input results/exports/experiment_2_analysis.csv \
      --targets total_time_s,cpu_mean \
      --features task_type,prompt_tokens,num_ctx,prompt_length,cold_start,model,concurrent_requests

Models (one per target): LinearRegression (baseline), RandomForestRegressor and
XGBRegressor. Text features are one-hot encoded; numeric features are standardised for
the linear model.

Evaluation: 5-fold cross-validation (shuffled, fixed seed). The two ensembles are
tuned with a small grid search *inside* each training fold (nested CV, inner 3-fold),
so the reported scores never use data that chose the hyperparameters. Metrics: MAE,
RMSE and R², reported as mean ± std over the 5 outer folds.

Data cleaning:
  - rows with cpu_mean == 0 are dropped (runs too short to be sampled, see analyze.py)
  - requested features that are constant, or on the excluded list (num_predict,
    steps/tool_calls duplicates, system RAM columns), are dropped with a message

Outputs: results/exports/model_metrics.csv (not tracked) and
results/figures/5_predicted_vs_actual.png (out-of-fold predictions).
"""

import argparse
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "results" / "exports" / "experiment_1_analysis.csv"
DEFAULT_METRICS = ROOT / "results" / "exports" / "model_metrics.csv"
DEFAULT_FIGURE = ROOT / "results" / "figures" / "5_predicted_vs_actual.png"
DEFAULT_TARGETS = ["total_time_s", "cpu_mean"]
DEFAULT_FEATURES = ["task_type", "prompt_tokens", "num_ctx", "prompt_length", "cold_start"]

# Never used as features: no effect / duplicates / drifting system RAM (see analyze.py).
EXCLUDED_FEATURES = {
    "num_predict": "no effect in experiment_1",
    "steps": "duplicate of tool_calls (r = 1.00) and only known after the run",
    "tool_calls": "duplicate of steps (r = 1.00) and only known after the run",
    "ram_mean_mb": "system RAM drifts overnight",
    "ram_peak_mb": "system RAM drifts overnight",
    "background_ram_free_mb": "system RAM drifts overnight",
    "system_ram_start_mb": "system RAM drifts overnight",
}

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3
GRIDS = {
    "RandomForest": {
        "model__n_estimators": [200, 500],
        "model__max_depth": [None, 10],
        "model__min_samples_leaf": [1, 5],
    },
    "XGBoost": {
        "model__n_estimators": [200, 500],
        "model__max_depth": [3, 6],
        "model__learning_rate": [0.05, 0.1],
    },
}

# Chart ink (reference palette, light mode)
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SERIES = "#e1e0d9", "#c3c2b7", "#2a78d6"


def select_features(df: pd.DataFrame, requested: list[str]) -> list[str]:
    features = []
    for f in requested:
        if f not in df.columns:
            raise SystemExit(f"feature '{f}' is not a column of the input")
        if f in EXCLUDED_FEATURES:
            print(f"  dropped feature {f}: {EXCLUDED_FEATURES[f]}")
        elif df[f].nunique(dropna=False) <= 1:
            print(f"  dropped feature {f}: constant")
        else:
            features.append(f)
    return features


def make_models(categorical: list[str], numeric: list[str]) -> dict[str, Pipeline]:
    def prep(scale: bool) -> ColumnTransformer:
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler() if scale else "passthrough", numeric),
        ])

    return {
        "LinearRegression": Pipeline([("prep", prep(True)), ("model", LinearRegression())]),
        "RandomForest": Pipeline([("prep", prep(False)),
                                  ("model", RandomForestRegressor(random_state=SEED, n_jobs=-1))]),
        "XGBoost": Pipeline([("prep", prep(False)),
                             ("model", XGBRegressor(random_state=SEED, n_jobs=-1,
                                                    objective="reg:squarederror"))]),
    }


def evaluate(pipe: Pipeline, name: str, X: pd.DataFrame, y: pd.Series,
             importance: bool = False):
    """Nested CV. Returns per-fold metrics, out-of-fold predictions, chosen params and,
    if requested, permutation importance per original feature and fold (increase in MAE
    on the held-out fold when the feature is shuffled)."""
    outer = KFold(OUTER_FOLDS, shuffle=True, random_state=SEED)
    inner = KFold(INNER_FOLDS, shuffle=True, random_state=SEED)
    folds, params, importances = [], [], []
    oof = pd.Series(np.nan, index=y.index)
    for train_idx, test_idx in outer.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        if name in GRIDS:
            search = GridSearchCV(pipe, GRIDS[name], cv=inner,
                                  scoring="neg_root_mean_squared_error", n_jobs=1)
            search.fit(X_tr, y_tr)
            fitted = search.best_estimator_
            params.append(tuple(sorted((k.replace("model__", ""), v)
                                       for k, v in search.best_params_.items())))
        else:
            fitted = pipe.fit(X_tr, y_tr)
        pred = fitted.predict(X_te)
        oof.iloc[test_idx] = pred
        folds.append({"mae": mean_absolute_error(y_te, pred),
                      "rmse": mean_squared_error(y_te, pred) ** 0.5,
                      "r2": r2_score(y_te, pred)})
        if importance:
            pi = permutation_importance(fitted, X_te, y_te, n_repeats=10, random_state=SEED,
                                        scoring="neg_mean_absolute_error")
            importances.append(pd.Series(pi.importances_mean, index=X.columns))
    imp = pd.DataFrame(importances) if importance else None
    return pd.DataFrame(folds), oof, params, imp


def plot_importance(imps: dict, targets: list[str], models: list[str], path: Path,
                    title: str) -> None:
    """Grouped horizontal bars: mean permutation importance over folds, ± std."""
    colors = {"LinearRegression": "#2a78d6", "RandomForest": "#eb6834", "XGBoost": "#1baf7a"}
    units = {"total_time_s": "s", "cpu_mean": "% CPU"}
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 3.6), facecolor=SURFACE,
                             squeeze=False)
    for ax, target in zip(axes[0], targets):
        order = imps[(target, models[-1])].mean().sort_values().index  # sort by last model
        h = 0.8 / len(models)
        for k, model in enumerate(models):
            imp = imps[(target, model)][order]
            ypos = np.arange(len(order)) + (k - (len(models) - 1) / 2) * h
            ax.barh(ypos, imp.mean(), height=h * 0.9, xerr=imp.std(), color=colors[model],
                    label=model, error_kw={"ecolor": INK_2, "elinewidth": 0.8, "capsize": 2})
        ax.set_yticks(range(len(order)), order)
        ax.set_facecolor(SURFACE)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(AXIS)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)
        ax.set_title(target, color=INK, fontsize=10, loc="left")
        ax.set_xlabel(f"increase in MAE when shuffled ({units.get(target, '')})",
                      color=INK_2, fontsize=8)
    axes[0][-1].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_predictions(preds: dict, df: pd.DataFrame, targets: list[str], models: list[str],
                     path: Path) -> None:
    fig, axes = plt.subplots(len(targets), len(models), figsize=(4 * len(models), 3.8 * len(targets)),
                             facecolor=SURFACE, squeeze=False)
    labels = {"total_time_s": "total time (s)", "cpu_mean": "CPU mean (%)"}
    for i, target in enumerate(targets):
        y = df[target]
        lo, hi = y.min(), y.max()
        pad = (hi - lo) * 0.05
        for j, model in enumerate(models):
            ax = axes[i, j]
            p, r2 = preds[(target, model)]
            ax.set_facecolor(SURFACE)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, linewidth=1,
                    linestyle="--", zorder=1)
            ax.scatter(y, p, s=14, color=SERIES, alpha=0.55, edgecolors=SURFACE,
                       linewidths=0.4, zorder=2)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_title(f"{model}  (R² {r2:.2f})", color=INK, fontsize=9, loc="left")
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=7)
            name = labels.get(target, target)
            ax.set_xlabel(f"actual {name}", color=INK_2, fontsize=8)
            ax.set_ylabel(f"predicted {name}", color=INK_2, fontsize=8)
    fig.suptitle("Predicted vs actual (out-of-fold, 5-fold CV); dashed line = perfect prediction",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    p.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    p.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS)
    p.add_argument("--figure-out", type=Path, default=DEFAULT_FIGURE)
    p.add_argument("--scenario", default="default", help="label stored in the metrics file")
    p.add_argument("--append", action="store_true",
                   help="add to the metrics file (replacing rows of the same scenario + input)")
    p.add_argument("--importance-out", type=Path,
                   help="also compute permutation importance and save the plot here")
    args = p.parse_args()
    for attr in ("input", "metrics_out", "figure_out", "importance_out"):
        if getattr(args, attr) is not None:
            setattr(args, attr, getattr(args, attr).resolve())
    targets = args.targets.split(",")

    df = pd.read_csv(args.input, encoding="utf-8-sig")
    n0 = len(df)
    if "cpu_mean" in df.columns:
        df = df[df["cpu_mean"] != 0]
    df = df.dropna(subset=targets).reset_index(drop=True)
    print(f"{args.input.name}: {n0} rows, {len(df)} after dropping cpu_mean == 0 / missing targets")

    features = select_features(df, args.features.split(","))
    categorical = [f for f in features if df[f].dtype == object]
    numeric = [f for f in features if f not in categorical]
    print(f"  features: categorical={categorical} numeric={numeric}")
    X = df[features]

    warnings.filterwarnings("ignore", category=UserWarning)
    rows, preds, imps = [], {}, {}
    for target in targets:
        for name, pipe in make_models(categorical, numeric).items():
            folds, oof, params, imp = evaluate(pipe, name, X, df[target],
                                               importance=args.importance_out is not None)
            imps[(target, name)] = imp
            best = Counter(params).most_common(1)[0][0] if params else ()
            rows.append({
                "scenario": args.scenario, "input": args.input.name, "target": target,
                "model": name, "n": len(df),
                "features": ",".join(features),
                **{f"{m}_{s}": getattr(folds[m], s)() for m in ("mae", "rmse", "r2")
                   for s in ("mean", "std")},
                "best_params": ", ".join(f"{k}={v}" for k, v in best),
            })
            preds[(target, name)] = (oof, r2_score(df[target], oof))

    metrics = pd.DataFrame(rows)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    saved = metrics
    if args.append and args.metrics_out.exists():
        old = pd.read_csv(args.metrics_out, encoding="utf-8-sig")
        if "scenario" in old.columns:
            old = old[~((old["scenario"] == args.scenario) & (old["input"] == args.input.name))]
            saved = pd.concat([old, metrics], ignore_index=True)
    saved.to_csv(args.metrics_out, index=False, encoding="utf-8-sig")
    model_names = list(make_models([], []).keys())
    plot_predictions(preds, df, targets, model_names, args.figure_out)
    if args.importance_out:
        plot_importance(imps, targets, model_names, args.importance_out,
                        f"Permutation importance, scenario '{args.scenario}' "
                        "(mean ± std over 5 held-out folds)")
        print(f"Saved {args.importance_out.relative_to(ROOT)}")

    show = metrics[["target", "model"]].copy()
    for m in ("mae", "rmse", "r2"):
        show[m.upper()] = [f"{a:.2f} ± {s:.2f}" for a, s in zip(metrics[f"{m}_mean"],
                                                               metrics[f"{m}_std"])]
    show["best params (most frequent)"] = metrics["best_params"]
    print()
    print(show.to_string(index=False))
    print(f"\nSaved {args.metrics_out.relative_to(ROOT)} and {args.figure_out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
