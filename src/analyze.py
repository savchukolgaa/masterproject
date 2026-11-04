"""Exploratory analysis of the collected runs.

Usage: python src/analyze.py [--input results/exports/experiment_1_analysis.csv]

Prints data checks (missing values, constant columns, outliers), descriptive
statistics per task_type and the cold-start comparison. Saves figures to
results/figures/ and the full statistics to results/exports/ (not tracked by git).

Outliers use the IQR rule within each task_type: a value is an outlier if it lies
more than 1.5 x IQR outside the quartiles ("extreme": more than 3 x IQR).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "results" / "exports" / "experiment_1_analysis.csv"
FIG_DIR = ROOT / "results" / "figures"
STATS_DIR = ROOT / "results" / "exports"

ID_COLUMNS = ["run_id", "experiment_id"]
KEY_METRICS = {  # column -> axis label
    "cpu_mean": "System CPU, mean (%)",
    "ram_peak_mb": "System RAM, peak (MB)",
    "gpu_mem_peak_mb": "GPU memory, peak (MB)",
    "total_time_s": "Total time per run (s)",
}
SUMMARY_METRICS = [
    "total_time_s", "prompt_tokens", "output_tokens", "steps", "tool_calls",
    "tokens_per_s", "cpu_mean", "ollama_cpu_mean", "ram_peak_mb", "ollama_ram_peak_mb",
    "gpu_mean", "gpu_mem_peak_mb", "success_strict",
]
NEAR_CONSTANT_SHARE = 0.95  # most frequent value covers >= 95 % of rows

# Reference palette (light mode): categorical slots 1-3, chart ink and surfaces.
TASK_ORDER = ["a_no_tool", "b_one_tool", "c_multi_tool"]
TASK_LABELS = {"a_no_tool": "a: no tool", "b_one_tool": "b: one tool",
               "c_multi_tool": "c: multi-tool"}
TASK_COLORS = {"a_no_tool": "#2a78d6", "b_one_tool": "#eb6834", "c_multi_tool": "#1baf7a"}
SINGLE_SERIES = "#2a78d6"
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"])


# ---------------------------------------------------------------- checks

def missing_values(df: pd.DataFrame) -> pd.Series:
    m = df.isna().sum()
    return m[m > 0]


def constant_columns(df: pd.DataFrame) -> tuple[list[str], dict[str, float]]:
    constant, near = [], {}
    for col in df.columns:
        counts = df[col].value_counts(dropna=False)
        if len(counts) <= 1:
            constant.append(col)
        elif counts.iloc[0] / len(df) >= NEAR_CONSTANT_SHARE:
            near[col] = counts.iloc[0] / len(df)
    return constant, near


def outlier_counts(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = {}
    for col in metrics:
        n_out = n_ext = 0
        for _, g in df.groupby("task_type"):
            q1, q3 = g[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            n_out += int(((g[col] < q1 - 1.5 * iqr) | (g[col] > q3 + 1.5 * iqr)).sum())
            n_ext += int(((g[col] < q1 - 3 * iqr) | (g[col] > q3 + 3 * iqr)).sum())
        cold = df[df["cold_start"] == 1]
        rows[col] = {"outliers": n_out, "extreme": n_ext,
                     "max": df[col].max(), "max_is_cold": bool(df.loc[df[col].idxmax(), "cold_start"]),
                     "cold_runs_mean": cold[col].mean()}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- figures

def style_axes(ax, ylabel: str, xlabel: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=9)


def new_figure(ncols: int, nrows: int, size: tuple[float, float]):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, facecolor=SURFACE)
    return fig, np.atleast_1d(axes).ravel()


def save(fig, name: str, title: str) -> Path:
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def boxplots(df: pd.DataFrame, by: str, order: list, labels: list[str], colors: list[str],
             name: str, title: str, xlabel: str) -> Path:
    fig, axes = new_figure(2, 2, (10, 7))
    for ax, (col, ylabel) in zip(axes, KEY_METRICS.items()):
        data = [df.loc[df[by] == v, col].dropna() for v in order]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True,
                        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": MUTED,
                                    "markeredgecolor": "none", "alpha": 0.6},
                        medianprops={"color": INK, "linewidth": 1.5},
                        whiskerprops={"color": INK_2, "linewidth": 1},
                        capprops={"color": INK_2, "linewidth": 1})
        for patch, color in zip(bp["boxes"], colors):
            patch.set(facecolor=color, edgecolor=color, alpha=0.75, linewidth=1)
        ax.set_xticks(range(1, len(order) + 1), labels)
        style_axes(ax, ylabel, xlabel)
    return save(fig, name, title)


def scatter_prompt_vs_time(df: pd.DataFrame) -> Path:
    fig, axes = new_figure(1, 1, (8, 5.5))
    ax = axes[0]
    for task in TASK_ORDER:
        g = df[df["task_type"] == task]
        for cold, marker in ((0, "o"), (1, "D")):
            part = g[g["cold_start"] == cold]
            ax.scatter(part["prompt_tokens"], part["total_time_s"], s=30, marker=marker,
                       color=TASK_COLORS[task], alpha=0.75, edgecolors=SURFACE, linewidths=0.5)
    style_axes(ax, "Total time per run (s)", "Prompt tokens (sum over agent steps)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    handles = [Line2D([], [], marker="o", linestyle="", color=TASK_COLORS[t], markersize=7,
                      label=TASK_LABELS[t]) for t in TASK_ORDER]
    handles.append(Line2D([], [], marker="D", linestyle="", color=MUTED, markersize=6,
                          label="cold start (diamond)"))
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    return save(fig, "3_scatter_prompt_tokens_vs_time.png",
                "Prompt tokens vs total time, by task type")


def correlation_heatmap(df: pd.DataFrame, columns: list[str]) -> Path:
    corr = df[columns].corr()
    n = len(columns)
    fig, axes = new_figure(1, 1, (0.42 * n + 3, 0.42 * n + 2))
    ax = axes[0]
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), columns, rotation=60, ha="right", fontsize=7, color=INK_2)
    ax.set_yticks(range(n), columns, fontsize=7, color=INK_2)
    ax.tick_params(colors=MUTED, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(n):  # label only strong correlations, not every cell
        for j in range(n):
            r = corr.values[i, j]
            if i != j and abs(r) >= 0.5:
                ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=5.5,
                        color="#ffffff" if abs(r) >= 0.8 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK_2)
    cbar.outline.set_visible(False)
    cbar.set_label("Pearson r (values shown where |r| ≥ 0.5)", color=INK_2, fontsize=8)
    return save(fig, "4_correlation_heatmap.png", "Correlation of numeric columns")


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = p.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8-sig")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Input: {args.input.name}  rows={len(df)}  columns={len(df.columns)}  "
          f"task types={df['task_type'].value_counts().to_dict()}")

    # missing values
    miss = missing_values(df)
    print("\nMissing values:", "none" if miss.empty else miss.to_dict())

    # constant columns
    constant, near = constant_columns(df.drop(columns=ID_COLUMNS))
    print("Constant columns:", ", ".join(constant) or "none")
    print("Almost constant (top value >= 95 %):",
          ", ".join(f"{c} ({s:.0%})" for c, s in near.items()) or "none")

    # outliers
    out = outlier_counts(df, SUMMARY_METRICS[:-1])
    print("\nOutliers per metric (IQR rule within task_type):")
    print(out[["outliers", "extreme", "max", "max_is_cold"]].to_string(
        float_format=lambda v: f"{v:.1f}"))

    # descriptive statistics
    stats = df.groupby("task_type")[SUMMARY_METRICS].describe()
    stats.to_csv(STATS_DIR / "experiment_1_descriptive_stats.csv", encoding="utf-8-sig")
    summary = pd.DataFrame({
        t: [f"{g[m].mean():.1f} ({g[m].median():.1f})" for m in SUMMARY_METRICS]
        for t, g in df.groupby("task_type")}, index=SUMMARY_METRICS)
    print("\nDescriptive statistics per task_type: mean (median)")
    print(summary.to_string())

    # cold starts
    cold = df.groupby("cold_start")[["total_time_s", "cpu_mean", "ram_peak_mb",
                                     "gpu_mem_peak_mb", "ollama_ram_peak_mb"]].mean()
    print(f"\nCold starts: {int(df['cold_start'].sum())} of {len(df)} runs. Means (0 = warm, 1 = cold):")
    print(cold.round(1).to_string())

    # figures
    numeric = [c for c in df.select_dtypes("number").columns
               if c not in ID_COLUMNS and c not in constant]
    ctx_order = sorted(df["num_ctx"].dropna().unique())
    figures = [
        boxplots(df, "task_type", TASK_ORDER, [TASK_LABELS[t] for t in TASK_ORDER],
                 [TASK_COLORS[t] for t in TASK_ORDER], "1_boxplots_by_task_type.png",
                 "Resource usage and time by task type", "Task type"),
        boxplots(df, "num_ctx", ctx_order, [str(int(c)) for c in ctx_order],
                 [SINGLE_SERIES] * len(ctx_order), "2_boxplots_by_num_ctx.png",
                 "Resource usage and time by context size", "num_ctx (tokens)"),
        scatter_prompt_vs_time(df),
        correlation_heatmap(df, numeric),
    ]
    print("\nFigures:")
    for f in figures:
        print(f"  {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
