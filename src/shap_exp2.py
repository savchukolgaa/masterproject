"""SHAP for the best scenario-B model per target in experiment_2 (TreeExplainer).

Usage: python src/shap_exp2.py  (after src/train2.py)

For each target, the best tree model in scenario B by mean R² (RandomForest or
XGBoost; TreeSHAP needs a tree model) is refit on all rows with its most common CV
parameters. SHAP values are computed for a random sample of rows.

Figures (results/figures/):
  14_shap_beeswarm_<target>.png   summary (beeswarm) plot, one-hot columns as they are
  15_shap_mean_abs_B.png          mean |SHAP| per original feature (one-hot columns of a
                                  feature summed per row first; "model" = the model
                                  one-hot columns + model_size_b), one panel per target
Also prints the top 3 features per target.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from matplotlib.colors import LinearSegmentedColormap

from train import SEED, make_models
from train2 import DEFAULT_INPUT, METRICS_OUT, SCENARIOS, TARGETS, load

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "results" / "figures"
SAMPLE = 800
SURFACE, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                         "#e1e0d9", "#c3c2b7")
BAR = "#2a78d6"
# Diverging map for feature value (low blue -> neutral -> high red), reference palette.
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#2a78d6", "#f0efec", "#e34948"])


def best_tree(metrics: pd.DataFrame, target: str) -> pd.Series:
    rows = metrics[(metrics["scenario"] == "B") & (metrics["target"] == target)]
    overall = rows.sort_values("r2", ascending=False).iloc[0]
    trees = rows[rows["model"].isin(["RandomForest", "XGBoost"])]
    best = trees.sort_values("r2", ascending=False).iloc[0].copy()
    best["overall_best"] = overall["model"]
    return best


def tree_shap(model, X: np.ndarray) -> np.ndarray:
    """TreeSHAP values. XGBoost: its own TreeSHAP (pred_contribs), because shap's
    TreeExplainer cannot read the base_score format of xgboost 3.x. RandomForest:
    shap.TreeExplainer."""
    if hasattr(model, "get_booster"):
        contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return contribs[:, :-1]  # last column is the bias (expected value)
    return shap.TreeExplainer(model).shap_values(X)


def original_feature(name: str, categorical: list[str]) -> str:
    name = name.split("__", 1)[1]
    for c in categorical:
        if name.startswith(c + "_"):
            return c
    return name


def main() -> None:
    df = load(DEFAULT_INPUT)
    metrics = pd.read_csv(METRICS_OUT, encoding="utf-8-sig")
    cat, num = SCENARIOS["B"]
    sample = df.sample(min(SAMPLE, len(df)), random_state=SEED)
    FIGS.mkdir(parents=True, exist_ok=True)
    mean_abs, lines = {}, []

    for target in TARGETS:
        best = best_tree(metrics, target)
        pipe = make_models(cat, num)[best["model"]]
        params = json.loads(best["params"]) if isinstance(best["params"], str) else {}
        pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
        fit_rows = df[df[target].notna()]  # rows without a measurement are left out
        pipe.fit(fit_rows[cat + num], fit_rows[target])

        prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
        Xs = prep.transform(sample[cat + num])
        Xs = Xs.toarray() if hasattr(Xs, "toarray") else np.asarray(Xs)
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
        sv = tree_shap(model, Xs)

        plt.figure()
        shap.summary_plot(sv, pd.DataFrame(Xs, columns=names), show=False, cmap=VALUE_CMAP,
                          max_display=15, plot_size=(8, 5.5))
        fig = plt.gcf()
        fig.patch.set_facecolor(SURFACE)
        plt.title(f"SHAP, {target} ({best['model']}, scenario B, R² {best['r2']:.2f})",
                  color=INK, fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(FIGS / f"14_shap_beeswarm_{target}.png", dpi=150, facecolor=SURFACE)
        plt.close(fig)

        groups = [original_feature(n, cat) for n in prep.get_feature_names_out()]
        per_feature = (pd.DataFrame(sv, columns=groups).T.groupby(level=0).sum().T
                       .abs().mean().sort_values(ascending=False))
        mean_abs[target] = (per_feature, best)
        top = ", ".join(f"{f} {v:.3g}" for f, v in per_feature.head(3).items())
        note = "" if best["overall_best"] == best["model"] else \
            f" (overall best: {best['overall_best']})"
        lines.append(f"{target} [{best['model']}{note}, R² {best['r2']:.2f}]: {top}")

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(4.2 * len(TARGETS), 3.8))
    units = {"total_time_s": "s", "cpu_mean": "% CPU", "ollama_ram_peak_mb": "MB",
             "gpu_mem_peak_mb": "MB"}
    for ax, target in zip(axes, TARGETS):
        vals, best = mean_abs[target]
        vals = vals.iloc[::-1]
        ax.barh(range(len(vals)), vals.values, color=BAR, height=0.6, zorder=3)
        ax.set_yticks(range(len(vals)), vals.index, fontsize=8)
        ax.set_facecolor(SURFACE)
        ax.set_title(f"{target}\n{best['model']}, R² {best['r2']:.2f}", color=INK,
                     fontsize=9, loc="left")
        ax.set_xlabel(f"mean |SHAP| ({units[target]})", color=INK2, fontsize=8)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelcolor=INK2, length=0)
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle("Mean |SHAP| per feature (scenario B, one-hot columns summed per feature)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGS / "15_shap_mean_abs_B.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    print("TOP 3 SHAP FEATURES PER TARGET")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
