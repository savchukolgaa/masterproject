"""Model store: trained models, their metadata and measured strict-success rates."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_SNAPSHOT_DIR = ROOT / "data_snapshots"


@dataclass(frozen=True)
class ModelStore:
    """Everything the predictor needs. Load once with `load_store` and pass around."""

    metadata: dict
    models: dict          # target name -> fitted sklearn Pipeline
    success: pd.DataFrame  # columns: model, task_type, rate, n


def success_table(snapshot: pd.DataFrame, exclude_num_ctx: list[int]) -> pd.DataFrame:
    """Measured strict-success rate per (model, task_type), same rows as training."""
    rows = snapshot[~snapshot["num_ctx"].isin(exclude_num_ctx)]
    table = (rows.groupby(["model", "task_type"])["success_strict"]
             .agg(rate="mean", n="count").reset_index())
    return table


def load_store(models_dir: Path | str = DEFAULT_MODELS_DIR,
               snapshot: Path | str | None = None) -> ModelStore:
    """Read metadata.json, the joblib models and the snapshot named in the metadata."""
    models_dir = Path(models_dir)
    metadata = json.loads((models_dir / "metadata.json").read_text(encoding="utf-8"))
    models = {name: joblib.load(models_dir / info["file"])
              for name, info in metadata["targets"].items()}
    if snapshot is None:
        snapshot = DEFAULT_SNAPSHOT_DIR / metadata["snapshot"]["file"]
    df = pd.read_csv(snapshot, encoding="utf-8-sig")
    success = success_table(df, metadata["snapshot"]["excluded_num_ctx"])
    return ModelStore(metadata=metadata, models=models, success=success)
