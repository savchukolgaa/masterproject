"""Export the runs table to results/runs.csv and print a summary.

Usage: python src/export.py
"""

from pathlib import Path

import pandas as pd

from db import RUN_COLUMNS, connect

CSV_PATH = Path(__file__).resolve().parent.parent / "results" / "runs.csv"


def main() -> None:
    with connect() as conn:
        df = pd.read_sql(f"SELECT run_id, {', '.join(RUN_COLUMNS)} FROM runs ORDER BY run_id", conn)
        experiments = pd.read_sql("SELECT experiment_id, name FROM experiments", conn)

    df.to_csv(CSV_PATH, index=False)
    print(f"Exported {len(df)} runs to {CSV_PATH}")

    if df.empty:
        return
    df["valid"] = df["valid"].astype(bool)

    print("\nValid runs per task_type:")
    summary = df.groupby("task_type")["valid"].agg(valid="sum", total="count")
    print(summary.astype(int).to_string())
    print(f"\nTotal: {int(df['valid'].sum())} valid of {len(df)}")

    print("\nRuns per experiment:")
    per_exp = (df.merge(experiments, on="experiment_id")
                 .groupby("name")["valid"].agg(valid="sum", total="count"))
    print(per_exp.astype(int).to_string())


if __name__ == "__main__":
    main()
