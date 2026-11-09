"""experiment_2: per-model summary, functional-efficiency metrics, factor effects.

Usage: python src/analyze2.py
Input:  results/exports/experiment_2_analysis.csv (run src/export.py
        --analysis-experiment experiment_2 first) and results/logs/experiment_2_<alias>.log
Output: results/exports/exp2_summary.csv, efficiency.csv, exp2_effects.csv
        results/figures/9_quality_vs_time.png, 10_strict_by_model_task.png,
        11_resources_by_model.png, 12_concurrency_ctx_effects.png

Definitions:
- wait_s: total_time_s minus Ollama compute time (load + prompt eval + eval). This is
  the time a request spends outside the model, mostly waiting in the Ollama queue (one
  slot) plus tool and client overhead. It is an estimate; the queue is not measured
  directly.
- time per request (throughput): group_wall_s / concurrent_requests.
- prompt tokens per step: prompt_tokens / steps; at num_ctx 512 it shows when Ollama
  truncated the prompt to fit the context.
- Efficiency (per model and task type):
  - strict_per_s: strict success rate / mean total_time_s
  - strict_per_gb: strict success rate / mean Ollama RAM peak (GB)
  - tok_s_per_gb: mean tokens_per_s / mean Ollama RAM peak (GB)
  - strict_per_1k_out_tokens: strict successes per 1000 output tokens
"""

import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "results" / "exports"
FIGS = ROOT / "results" / "figures"
LOGS = ROOT / "results" / "logs"

# Model order by size; categorical colors in fixed order (dataviz reference palette).
MODELS = {"lfm3:1.7b-q4_K_M": ("lfm3", "lfm3:1.7b", 1.7),
          "granite4.1:3b": ("granite3b", "granite4.1:3b", 3.0),
          "granite4.1:8b": ("granite8b", "granite4.1:8b", 8.0)}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                         "#e1e0d9", "#c3c2b7")
TASKS = ["a_no_tool", "b_one_tool", "c_multi_tool"]


def load() -> pd.DataFrame:
    df = pd.read_csv(EXPORTS / "experiment_2_analysis.csv", encoding="utf-8-sig",
                     low_memory=False)
    df = df[df["valid"] == 1].copy()
    df["compute_s"] = (df["load_duration_s"] + df["prompt_eval_duration_s"]
                       + df["eval_duration_s"])
    df["wait_s"] = (df["total_time_s"] - df["compute_s"]).clip(lower=0)
    df["time_per_request_s"] = df["group_wall_s"] / df["concurrent_requests"]
    df["prompt_tokens_per_step"] = df["prompt_tokens"] / df["steps"]
    df["label"] = df["model"].map(lambda m: MODELS[m][1])
    return df


def session_info(alias: str) -> dict:
    """Start/end/duration of the (last) session from the model's log."""
    path = LOGS / f"experiment_2_{alias}.log"
    if not path.exists():
        return {}
    start = end = None
    for line in path.read_text(encoding="utf-8").splitlines():
        ts = line[:19]
        if " INFO start pid=" in line:
            start = ts
        elif re.search(r" INFO \S+ session \S+: ", line):
            end = ts
    if not (start and end):
        return {}
    fmt = "%Y-%m-%d %H:%M:%S"
    dur = datetime.strptime(end, fmt) - datetime.strptime(start, fmt)
    h, rem = divmod(int(dur.total_seconds()), 3600)
    return {"session_start": start[11:16], "session_end": end[11:16],
            "duration": f"{h} h {rem // 60:02d} min"}


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in df.groupby("model", sort=False):
        alias, label, _ = MODELS[model]
        per_type = g.groupby("task_type")["success_strict"].mean()
        rows.append({
            "model": label, "runs": len(g), "valid": int(g["valid"].sum()),
            "time_s": g["total_time_s"].mean(), "wait_s": g["wait_s"].mean(),
            "tok_s": g["tokens_per_s"].mean(), "out_tok": g["output_tokens"].mean(),
            "cpu_%": g["cpu_mean"].mean(), "ollama_cpu_%": g["ollama_cpu_mean"].mean(),
            "ollama_ram_peak_mb": g["ollama_ram_peak_mb"].mean(),
            "gpu_mem_peak_mb": g["gpu_mem_peak_mb"].mean(),
            "strict_%": 100 * g["success_strict"].mean(),
            **{f"strict_{t[0]}_%": 100 * per_type.get(t, float("nan")) for t in TASKS},
            "cold_groups": int(g.groupby("group_key")["cold_start"].max().sum()),
            "bg_cpu_%": g["background_cpu_corrected"].mean(),
            **session_info(alias),
        })
    order = [MODELS[m][1] for m in MODELS]
    return pd.DataFrame(rows).set_index("model").loc[order]


def efficiency(df: pd.DataFrame) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        rate = g["success_strict"].mean()
        ram_gb = g["ollama_ram_peak_mb"].mean() / 1024
        return pd.Series({
            "runs": len(g), "strict_rate": rate, "time_s": g["total_time_s"].mean(),
            "ram_gb": ram_gb, "tok_s": g["tokens_per_s"].mean(),
            "strict_per_s": rate / g["total_time_s"].mean(),
            "strict_per_gb": rate / ram_gb,
            "tok_s_per_gb": g["tokens_per_s"].mean() / ram_gb,
            "strict_per_1k_out_tokens": 1000 * g["success_strict"].sum() / g["output_tokens"].sum(),
        })
    by_type = df.groupby(["label", "task_type"]).apply(agg, include_groups=False)
    overall = df.groupby("label").apply(agg, include_groups=False)
    overall.index = pd.MultiIndex.from_product([overall.index, ["all"]])
    out = pd.concat([by_type, overall]).sort_index()
    order = [MODELS[m][1] for m in MODELS]
    return out.reindex(order, level=0)


def effects(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for factor in ("concurrent_requests", "num_ctx"):
        e = df.groupby(["label", factor]).agg(
            time_s=("total_time_s", "mean"), wait_s=("wait_s", "mean"),
            time_per_request_s=("time_per_request_s", "mean"),
            strict_pct=("success_strict", "mean"), success_pct=("success", "mean"),
            prompt_tok_per_step=("prompt_tokens_per_step", "mean"))
        e[["strict_pct", "success_pct"]] *= 100
        e = e.reset_index().rename(columns={factor: "level"})
        e.insert(1, "factor", factor)
        parts.append(e)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ figures

def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)


def save(fig, name: str) -> None:
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_quality_vs_time(eff: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = [MODELS[m][1] for m in MODELS]
    for color, label in zip(COLORS, labels):
        sub = eff.loc[label].drop(index="all")
        ax.scatter(sub["time_s"], 100 * sub["strict_rate"], s=sub["ram_gb"] * 120,
                   color=color, alpha=0.85, edgecolor=SURFACE, linewidth=2,
                   label=f"{label} (RAM {eff.loc[(label, 'all'), 'ram_gb']:.1f} GB)", zorder=3)
        for task, r in sub.iterrows():
            ax.annotate(task[0], (r["time_s"], 100 * r["strict_rate"]),
                        textcoords="offset points", xytext=(9, -3), color=INK2, fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_xlim(left=0)
    style(ax, "Strict success vs mean time per request (bubble area = Ollama RAM peak; "
              "a/b/c = task type)", "mean total_time_s (s)", "strict success (%)")
    leg = ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    for handle in leg.legend_handles:  # equal legend markers; RAM is in the label
        handle.set_sizes([60])
    save(fig, "9_quality_vs_time.png")


def fig_strict_by_model_task(eff: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = [MODELS[m][1] for m in MODELS]
    width = 0.26
    for i, (color, label) in enumerate(zip(COLORS, labels)):
        vals = [100 * eff.loc[(label, t), "strict_rate"] for t in TASKS]
        xs = [k + (i - 1) * (width + 0.02) for k in range(len(TASKS))]
        ax.bar(xs, vals, width=width, color=color, label=label, zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(range(len(TASKS)), TASKS)
    ax.set_ylim(0, 110)
    style(ax, "Strict success by model and task type (experiment_2)", "task type",
          "strict success (%)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=3, loc="upper right")
    save(fig, "10_strict_by_model_task.png")


def fig_resources(summ: pd.DataFrame) -> None:
    panels = [("cpu_%", "System CPU mean (%)"), ("ollama_ram_peak_mb", "Ollama RAM peak (MB)"),
              ("gpu_mem_peak_mb", "GPU memory peak (MB)")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (col, title) in zip(axes, panels):
        vals = summ[col]
        ax.bar(range(len(vals)), vals.values, color=COLORS, width=0.6, zorder=3)
        for k, v in enumerate(vals.values):
            ax.text(k, v * 1.02, f"{v:.0f}", ha="center", color=INK2, fontsize=8)
        ax.set_xticks(range(len(vals)), vals.index, fontsize=8)
        style(ax, title, "", "")
    save(fig, "11_resources_by_model.png")


def fig_effects(eff_tab: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    labels = [MODELS[m][1] for m in MODELS]
    spec = [("concurrent_requests", "time_per_request_s", "Time per request (group wall / n), s"),
            ("concurrent_requests", "strict_pct", "Strict success, %"),
            ("num_ctx", "time_s", "Mean total_time_s, s"),
            ("num_ctx", "strict_pct", "Strict success, %")]
    for ax, (factor, col, title) in zip(axes.flat, spec):
        sub = eff_tab[eff_tab["factor"] == factor]
        for color, label in zip(COLORS, labels):
            s = sub[sub["label"] == label]
            xs = range(len(s))
            ax.plot(xs, s[col], color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=label, zorder=3)
            ax.set_xticks(list(xs), [str(int(v)) for v in s["level"]])
        ax.set_ylim(bottom=0)
        style(ax, title, factor, "")
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    save(fig, "12_concurrency_ctx_effects.png")


def main() -> None:
    pd.set_option("display.width", 200)
    df = load()
    summ = summary(df)
    eff = efficiency(df)
    eff_tab = effects(df)
    EXPORTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    summ.to_csv(EXPORTS / "exp2_summary.csv", encoding="utf-8-sig")
    eff.to_csv(EXPORTS / "efficiency.csv", encoding="utf-8-sig")
    eff_tab.to_csv(EXPORTS / "exp2_effects.csv", index=False, encoding="utf-8-sig")

    print("SUMMARY\n" + summ.round(1).T.to_string())
    print("\nEFFICIENCY\n" + eff.round(3).to_string())
    print("\nEFFECTS\n" + eff_tab.round(1).to_string(index=False))
    trunc = (df.groupby(["label", "num_ctx", "prompt_length"])["prompt_tokens_per_step"]
             .max().unstack("num_ctx").round(0))
    print("\nMAX PROMPT TOKENS PER STEP (truncation check)\n" + trunc.to_string())

    fig_quality_vs_time(eff)
    fig_strict_by_model_task(eff)
    fig_resources(summ)
    fig_effects(eff_tab)
    print("\nfigures: 9_quality_vs_time, 10_strict_by_model_task, 11_resources_by_model, "
          "12_concurrency_ctx_effects")


if __name__ == "__main__":
    main()
