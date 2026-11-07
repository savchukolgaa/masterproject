"""Export runs to results/exports/.

Usage: python src/export.py [--analysis-experiment experiment_1]

Writes:
  results/exports/<experiment>.csv            all runs of one experiment (one file each)
  results/exports/<experiment>_analysis.csv   analysis set: one experiment, valid = 1,
                                              without the long text columns
  results/exports/all_experiments.xlsx        one sheet per experiment

CSV files are UTF-8 with BOM (opens correctly in Excel) and comma-separated. Line
breaks inside text are replaced by spaces, and "|" in the key columns (combo_key,
group_key) is replaced by "_". A file that is open in another program
(locked) is skipped with a warning.
"""

import argparse
import re
from pathlib import Path

import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from db import RUN_COLUMNS, connect

EXPORT_DIR = Path(__file__).resolve().parent.parent / "results" / "exports"
LONG_TEXT_COLUMNS = ["task_text", "final_answer", "tool_call_args"]
KEY_COLUMNS = ["combo_key", "group_key"]  # "|"-separated ids in the database
EXCEL_CELL_LIMIT = 32767


def load_runs() -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql(
            f"""SELECT e.name AS experiment, r.run_id, {', '.join('r.' + c for c in RUN_COLUMNS)}
                FROM runs r JOIN experiments e USING (experiment_id)
                ORDER BY e.experiment_id, r.run_id""", conn)


def flatten_text(df: pd.DataFrame) -> pd.DataFrame:
    """Replace line breaks (and tabs) in text columns by single spaces."""
    df = df.copy()
    for col in df.select_dtypes(include="object"):
        df[col] = df[col].map(
            lambda v: re.sub(r"[\r\n\t]+", " ", v).strip() if isinstance(v, str) else v)
    return df


def safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name)


def excel_friendly(df: pd.DataFrame) -> pd.DataFrame:
    """Key columns use "_" instead of "|" (the database keeps "|")."""
    df = df.copy()
    for col in KEY_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(lambda v: v.replace("|", "_") if isinstance(v, str) else v)
    return df


def write_csv(df: pd.DataFrame, path: Path) -> bool:
    """UTF-8 with BOM, comma-separated, with Excel-friendly key columns."""
    try:
        excel_friendly(df).to_csv(path, index=False, sep=",", encoding="utf-8-sig")
        return True
    except PermissionError:
        print(f"WARNING: {path.name} is open in another program, skipped")
        return False


def write_xlsx(groups: dict[str, pd.DataFrame], path: Path) -> bool:
    def excel_safe(v):
        if isinstance(v, str):
            return ILLEGAL_CHARACTERS_RE.sub("", v)[:EXCEL_CELL_LIMIT]
        return v

    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            used = set()
            for name, df in groups.items():
                sheet = re.sub(r"[\[\]:*?/\\]", "_", name)[:31]
                base, i = sheet, 2
                while sheet.lower() in used:  # sheet names must be unique
                    sheet = f"{base[:28]}_{i}"
                    i += 1
                used.add(sheet.lower())
                df.map(excel_safe).to_excel(writer, sheet_name=sheet, index=False)
        return True
    except PermissionError:
        print(f"WARNING: {path.name} is open in another program, skipped")
        return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--analysis-experiment", default="experiment_1")
    args = p.parse_args()

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    runs = flatten_text(load_runs())
    groups = {name: g.drop(columns="experiment").reset_index(drop=True)
              for name, g in runs.groupby("experiment", sort=False)}

    written = sum(write_csv(df, EXPORT_DIR / f"{safe_name(name)}.csv")
                  for name, df in groups.items())

    exp = args.analysis_experiment
    full = groups.get(exp, pd.DataFrame(columns=["run_id", *RUN_COLUMNS]))
    analysis = full[full["valid"] == 1].drop(columns=LONG_TEXT_COLUMNS)
    written += write_csv(analysis, EXPORT_DIR / f"{safe_name(exp)}_analysis.csv")
    written += write_xlsx(groups, EXPORT_DIR / "all_experiments.xlsx")

    print(f"Exported to {EXPORT_DIR} ({written} files written)")
    print(f"{'experiment':22}{'rows':>6}{'valid':>7}")
    for name, df in groups.items():
        print(f"{name:22}{len(df):>6}{int(df['valid'].sum()):>7}")
    print(f"{exp + ' (analysis)':22}{len(analysis):>6}{len(analysis):>7}")


if __name__ == "__main__":
    main()
