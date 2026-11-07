"""Thermal / throttling drift check for one model in experiment_2.

Compares the first and the last pass (pass_number 1 vs 6). Each pass contains every
group definition (task_type, num_ctx, concurrent_requests, prompt_length) exactly once,
so only definitions present in both passes are compared (paired). Note: the task
phrasings differ between passes (pass p starts at phrasing p-1), so a part of any
difference can come from the phrasings, not from the hardware.

Also saves a line plot of mean total_time_s by pass_number.

Usage: python src/drift_check.py [--model granite8b] [--experiment experiment_2]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from collect2 import resolve_model
from db import connect

FIG_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
GROUP_DEF = ["task_type", "num_ctx", "concurrent_requests", "prompt_length"]
METRICS = ["total_time_s", "tokens_per_s", "cpu_mean"]
DRIFT_LIMIT_PCT = 10.0

# Reference palette (dataviz skill): one series, recessive grid and axes.
BLUE, SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")


def load(experiment: str, model: str) -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql(
            "SELECT r.* FROM runs r JOIN experiments e USING (experiment_id) "
            "WHERE e.name = ? AND r.model = ? AND r.valid = 1", conn,
            params=(experiment, model))


def compare(df: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    a = df[df.pass_number == first]
    b = df[df.pass_number == last]
    common = (a[GROUP_DEF].drop_duplicates()
              .merge(b[GROUP_DEF].drop_duplicates(), on=GROUP_DEF))
    a = a.merge(common, on=GROUP_DEF)
    b = b.merge(common, on=GROUP_DEF)
    out = pd.DataFrame({f"pass {first}": a[METRICS].mean(), f"pass {last}": b[METRICS].mean()})
    out["change %"] = (out[f"pass {last}"] / out[f"pass {first}"] - 1) * 100
    out.attrs["groups"] = len(common)
    out.attrs["rows"] = (len(a), len(b))
    return out


def plot(by_pass: pd.Series, model: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(by_pass.index, by_pass.values, color=BLUE, linewidth=2, marker="o",
            markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
    for x in (by_pass.index[0], by_pass.index[-1]):  # selective direct labels: ends only
        ax.annotate(f"{by_pass[x]:.1f} s", (x, by_pass[x]), textcoords="offset points",
                    xytext=(0, 10), ha="center", color=INK2, fontsize=9)
    ax.set_xticks(by_pass.index)
    ax.set_ylim(0, by_pass.max() * 1.25)
    ax.set_xlabel("pass_number", color=INK2)
    ax.set_ylabel("mean total_time_s (s)", color=INK2)
    ax.set_title(f"Mean request time by pass, {model} (experiment_2)", color=INK,
                 fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="granite8b")
    p.add_argument("--experiment", default="experiment_2")
    args = p.parse_args()
    spec = resolve_model(args.model)
    df = load(args.experiment, spec["model"])
    first, last = int(df.pass_number.min()), int(df.pass_number.max())

    table = compare(df, first, last)
    print(f"{spec['model']}: {table.attrs['groups']} identical group definitions, "
          f"rows {table.attrs['rows'][0]} vs {table.attrs['rows'][1]}")
    print(table.round(2).to_string())
    worst = table["change %"].abs().max()
    print(f"drift above {DRIFT_LIMIT_PCT:.0f} %: {'YES' if worst > DRIFT_LIMIT_PCT else 'no'} "
          f"(largest |change| {worst:.1f} %)")

    by_pass = df.groupby("pass_number")["total_time_s"].mean()
    print("mean total_time_s by pass: "
          + ", ".join(f"{k}: {v:.2f}" for k, v in by_pass.items()))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"8_drift_time_by_pass_{args.experiment}_{spec['alias']}.png"
    plot(by_pass, spec["model"], path)
    print(f"figure: {path.relative_to(FIG_DIR.parent.parent)}")


if __name__ == "__main__":
    main()
