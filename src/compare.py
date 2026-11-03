"""Compare agent configurations (model + prompt variant) within one experiment.

Usage: python src/compare.py [--experiment NAME] [--valid-only]
"""

import argparse

import pandas as pd

from db import connect


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="model_compare")
    parser.add_argument("--valid-only", action="store_true")
    args = parser.parse_args()

    with connect() as conn:
        df = pd.read_sql(
            """SELECT r.* FROM runs r JOIN experiments e USING (experiment_id)
               WHERE e.name = ? AND r.task_type != 'benchmark'""",
            conn, params=(args.experiment,),
        )
    if args.valid_only:
        df = df[df["valid"] == 1]
    if df.empty:
        print("No runs found.")
        return

    df["config"] = df["model"] + " / " + df["prompt_variant"].fillna("default")
    df["success_strict"] = df["success_strict"].astype(float)
    df["success"] = df["success"].astype(float)

    strict = df.pivot_table(index="config", columns="task_type", values="success_strict",
                            aggfunc=lambda s: f"{int(s.sum())}/{len(s)}")
    totals = df.groupby("config").agg(
        success=("success", lambda s: f"{int(s.sum())}/{len(s)}"),
        strict=("success_strict", lambda s: f"{int(s.sum())}/{len(s)}"),
        time_s=("total_time_s", "mean"),
        tok_per_s=("tokens_per_s", "mean"),
        steps=("steps", "mean"),
        tool_calls=("tool_calls", "mean"),
        valid=("valid", lambda s: f"{int(s.sum())}/{len(s)}"),
    )
    table = strict.add_prefix("strict_").join(totals).round(2)
    print(f"Experiment '{args.experiment}'" + (" (valid runs only)" if args.valid_only else ""))
    print(table.to_string())


if __name__ == "__main__":
    main()
