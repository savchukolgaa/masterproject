"""Build the aggregated data snapshot for the prediction app.

Usage: python src/build_snapshot.py [--input results/exports/experiment_2_analysis.csv]
                                    [--output data_snapshots/experiment_2_snapshot.csv]

Reads the analysis export of experiment_2 (src/export.py) and keeps only an explicit
whitelist of columns: the scenario B features, the targets, group_key (grouped CV),
success_strict (strict-success estimate) and pass_number (B+ diagnostics). Ids,
timestamps and long text columns never reach the snapshot. Only valid runs are kept;
all num_ctx values stay in the snapshot, filtering is done by src/train_models.py.

Writes a UTF-8 CSV with BOM, like src/export.py.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "results" / "exports" / "experiment_2_analysis.csv"
DEFAULT_OUTPUT = ROOT / "data_snapshots" / "experiment_2_snapshot.csv"

FEATURE_COLUMNS = ["model", "task_type", "prompt_length", "num_ctx",
                   "concurrent_requests", "cold_start"]
TARGET_COLUMNS = ["total_time_s", "cpu_mean", "ollama_ram_peak_mb", "gpu_mem_peak_mb"]
EXTRA_COLUMNS = ["group_key", "success_strict", "pass_number"]
SNAPSHOT_COLUMNS = FEATURE_COLUMNS + TARGET_COLUMNS + EXTRA_COLUMNS


def build_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Valid runs only, whitelisted columns only, stable integer types."""
    missing = [c for c in SNAPSHOT_COLUMNS + ["valid"] if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing columns: {missing}")
    snap = df.loc[df["valid"] == 1, SNAPSHOT_COLUMNS].reset_index(drop=True)
    for col in ("num_ctx", "concurrent_requests", "cold_start", "success_strict",
                "pass_number"):
        snap[col] = snap[col].astype(int)
    return snap


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()
    df = pd.read_csv(args.input, encoding="utf-8-sig", low_memory=False)
    snap = build_snapshot(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    snap.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"saved {args.output} ({len(snap)} rows, {len(snap.columns)} columns)")


if __name__ == "__main__":
    main()
