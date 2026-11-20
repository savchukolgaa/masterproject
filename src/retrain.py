"""Guarded retraining: validate a snapshot, train into staging, swap with a backup.

The live models in `models/` are only replaced after the new snapshot passed the schema
checks, training finished and the new models loaded and predicted finite values. The
previous models are copied to `results/backups/models_previous/` before the swap and
restored if the swap fails. No web code here (the API calls this module only).
"""

import hashlib
import io
import json
import math
import shutil
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

import train_models
from build_snapshot import SNAPSHOT_COLUMNS
from predictor import Config, load_store, predict
from train2 import MODEL_SIZE_B, OUTER_FOLDS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_SNAPSHOT_DIR = ROOT / "data_snapshots"
DEFAULT_SNAPSHOT = train_models.DEFAULT_SNAPSHOT
DEFAULT_BACKUP_DIR = ROOT / "results" / "backups" / "models_previous"
DEFAULT_EXCLUDE_NUM_CTX = [512]
STAGING_NAME = ".staging"

TASK_TYPES = {"a_no_tool", "b_one_tool", "c_multi_tool"}
PROMPT_LENGTHS = {"short", "medium", "long"}
INT_COLUMNS = ["num_ctx", "concurrent_requests", "cold_start", "success_strict",
               "pass_number"]
BINARY_COLUMNS = ["cold_start", "success_strict"]
POSITIVE_COLUMNS = ["num_ctx", "concurrent_requests", "pass_number"]
NULLABLE_TARGETS = {"gpu_mem_peak_mb"}  # GPU memory is missing for some runs
MIN_GROUPS = 50  # distinct group_key after the num_ctx exclusion (nested grouped CV)
MAX_UPLOAD_MB = 20

_LOCK = threading.Lock()


class SchemaError(ValueError):
    """The snapshot does not match the training schema. Nothing was changed."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


class RetrainError(RuntimeError):
    """Training or the swap failed. The previous models are still in use."""


class RetrainBusy(RuntimeError):
    """Another retrain is running."""


@dataclass
class RetrainResult:
    source: str          # "snapshot" or "upload"
    snapshot: dict       # file, rows_used, groups_used, excluded_num_ctx
    previous: dict | None  # target -> metrics of the replaced models
    new: dict            # target -> metrics of the new models
    backup_dir: str
    snapshot_path: str   # CSV the new models were trained on (for load_store)

    def to_dict(self) -> dict:
        return asdict(self)


def read_upload(data: bytes, max_mb: float = MAX_UPLOAD_MB) -> pd.DataFrame:
    """Parse an uploaded CSV. Raises SchemaError for empty, oversized or unreadable files."""
    if not data:
        raise SchemaError(["the uploaded file is empty"])
    if len(data) > max_mb * 1024 * 1024:
        raise SchemaError([f"the uploaded file is larger than {max_mb} MB"])
    try:
        return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError,
            ValueError) as exc:
        raise SchemaError([f"the uploaded file is not a readable CSV: {exc}"]) from exc


def _bad_values(series: pd.Series, allowed: set) -> list:
    return sorted({str(v) for v in series.dropna().unique()} - allowed)


def validate_snapshot(df: pd.DataFrame,
                      exclude_num_ctx: list[int] = DEFAULT_EXCLUDE_NUM_CTX,
                      min_groups: int = MIN_GROUPS) -> list[str]:
    """Return schema errors (empty list = the snapshot can be used for training)."""
    errors = []
    missing = [c for c in SNAPSHOT_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in SNAPSHOT_COLUMNS]
    if missing:
        errors.append(f"missing columns: {missing}")
    if extra:
        errors.append(f"unexpected columns: {extra}")
    if errors:
        return errors
    if df.empty:
        return ["the snapshot has no rows"]

    for col, allowed in (("model", set(MODEL_SIZE_B)), ("task_type", TASK_TYPES),
                         ("prompt_length", PROMPT_LENGTHS)):
        if df[col].isna().any():
            errors.append(f"{col} has empty values")
        bad = _bad_values(df[col].astype(str).where(df[col].notna()), allowed)
        if bad:
            errors.append(f"unknown {col} values: {bad} (allowed: {sorted(allowed)})")

    for col in INT_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any() or (values != values.round()).any():
            errors.append(f"{col} must contain integers only")
            continue
        if col in BINARY_COLUMNS and not values.isin([0, 1]).all():
            errors.append(f"{col} must be 0 or 1")
        if col in POSITIVE_COLUMNS and (values <= 0).any():
            errors.append(f"{col} must be positive")

    for col in train_models.TARGETS:
        values = pd.to_numeric(df[col], errors="coerce")
        if (values.isna() & df[col].notna()).any():
            errors.append(f"{col} must be numeric")
            continue
        if col not in NULLABLE_TARGETS and values.isna().any():
            errors.append(f"{col} has empty values")
        if (values < 0).any() or not values.dropna().map(math.isfinite).all():
            errors.append(f"{col} must be finite and >= 0")
        if values.notna().sum() == 0:
            errors.append(f"{col} has no values")

    if df["group_key"].isna().any() or (df["group_key"].astype(str).str.strip() == "").any():
        errors.append("group_key has empty values")
    if errors:
        return errors

    used = df[~pd.to_numeric(df["num_ctx"]).isin(exclude_num_ctx)]
    groups = used["group_key"].nunique()
    if groups < max(min_groups, OUTER_FOLDS):
        errors.append(f"too few groups for grouped CV: {groups} distinct group_key after "
                      f"excluding num_ctx {exclude_num_ctx}, need at least {min_groups}")
    absent = sorted(set(MODEL_SIZE_B) - set(used["model"]))
    if absent:
        errors.append(f"no rows for models: {absent}")
    return errors


def metrics(metadata: dict) -> dict:
    """Per-target metrics shown to the user (plain floats)."""
    return {name: {"algorithm": info["algorithm"], "r2": info["cv"]["r2"],
                   "mae": info["cv"]["mae"], "rmse": info["cv"]["rmse"],
                   "n_rows": info["n_rows"], "range_only": info["range_only"]}
            for name, info in metadata["targets"].items()}


def _model_files(models_dir: Path) -> list[Path]:
    """metadata.json and the model files it names (empty if there are no models yet)."""
    meta_path = models_dir / "metadata.json"
    if not meta_path.exists():
        return []
    meta = load_metadata(models_dir)
    return [models_dir / info["file"] for info in meta["targets"].values()] + [meta_path]


def load_metadata(models_dir: Path) -> dict:
    return json.loads((models_dir / "metadata.json").read_text(encoding="utf-8"))


def smoke_check(models_dir: Path, snapshot: Path) -> None:
    """New models must load and give finite predictions for every trained model."""
    store = load_store(models_dir, snapshot=snapshot)
    ranges = store.metadata["training_ranges"]
    for model in ranges["model"]["values"]:
        config = Config(model=model, task_type=ranges["task_type"]["values"][0],
                        prompt_length=ranges["prompt_length"]["values"][0],
                        num_ctx=int(ranges["num_ctx"]["values"][0]),
                        concurrent_requests=int(ranges["concurrent_requests"]["values"][0]),
                        cold_start=0)
        for name, target in predict(store, config).targets.items():
            values = [target.low, target.high] + ([] if target.value is None
                                                 else [target.value])
            if not all(math.isfinite(v) for v in values):
                raise RetrainError(f"{name} prediction for {model} is not finite")


def backup_models(models_dir: Path, backup_dir: Path) -> None:
    """Replace the backup with a copy of the current live models."""
    files = _model_files(models_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    backup_dir.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, backup_dir / path.name)


def restore_backup(models_dir: Path | str = DEFAULT_MODELS_DIR,
                   backup_dir: Path | str = DEFAULT_BACKUP_DIR) -> None:
    """Copy the backed-up models back into the models dir (metadata.json last)."""
    models_dir, backup_dir = Path(models_dir), Path(backup_dir)
    files = sorted(backup_dir.iterdir(), key=lambda p: p.name == "metadata.json")
    if not any(p.name == "metadata.json" for p in files):
        raise RetrainError(f"no backup in {backup_dir}")
    models_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        shutil.copy2(path, models_dir / path.name)


def swap_in(staging: Path, models_dir: Path) -> None:
    """Move the staged models into the live dir; metadata.json last."""
    meta = load_metadata(staging)
    for info in meta["targets"].values():
        shutil.move(str(staging / info["file"]), str(models_dir / info["file"]))
    shutil.move(str(staging / "metadata.json"), str(models_dir / "metadata.json"))


def _store_upload(df: pd.DataFrame, data: bytes, snapshot_dir: Path) -> tuple[Path, bool]:
    """Save an uploaded snapshot under a content-hash name; return (path, newly created)."""
    path = snapshot_dir / f"uploaded_{hashlib.sha256(data).hexdigest()[:12]}.csv"
    if path.exists():
        return path, False
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path, True


def retrain(upload: bytes | None = None,
            models_dir: Path | str = DEFAULT_MODELS_DIR,
            backup_dir: Path | str = DEFAULT_BACKUP_DIR,
            snapshot_dir: Path | str = DEFAULT_SNAPSHOT_DIR,
            default_snapshot: Path | str = DEFAULT_SNAPSHOT,
            exclude_num_ctx: list[int] = DEFAULT_EXCLUDE_NUM_CTX) -> RetrainResult:
    """Retrain from an uploaded CSV (bytes) or, without upload, from the default snapshot.

    Raises SchemaError (nothing changed), RetrainBusy, or RetrainError (previous models
    kept or restored).
    """
    if not _LOCK.acquire(blocking=False):
        raise RetrainBusy("a retrain is already running")
    try:
        return _retrain(upload, Path(models_dir), Path(backup_dir), Path(snapshot_dir),
                        Path(default_snapshot), list(exclude_num_ctx))
    finally:
        _LOCK.release()


def _retrain(upload, models_dir, backup_dir, snapshot_dir, default_snapshot,
             exclude_num_ctx) -> RetrainResult:
    if upload is None:
        source, df = "snapshot", pd.read_csv(default_snapshot, encoding="utf-8-sig")
    else:
        source, df = "upload", read_upload(upload)
    errors = validate_snapshot(df, exclude_num_ctx)
    if errors:
        raise SchemaError(errors)

    created = False
    if upload is None:
        snapshot = default_snapshot
    else:
        snapshot, created = _store_upload(df, upload, snapshot_dir)

    previous = metrics(load_metadata(models_dir)) \
        if (models_dir / "metadata.json").exists() else None
    staging = models_dir / STAGING_NAME
    if staging.exists():
        shutil.rmtree(staging)
    try:
        try:
            meta = train_models.train(snapshot.resolve(), staging, exclude_num_ctx)
            smoke_check(staging, snapshot)
        except RetrainError:
            raise
        except Exception as exc:
            raise RetrainError(f"training failed, previous models kept: {exc}") from exc

        backup_models(models_dir, backup_dir)
        try:
            swap_in(staging, models_dir)
        except Exception as exc:
            if (backup_dir / "metadata.json").exists():
                restore_backup(models_dir, backup_dir)
            raise RetrainError(f"swap failed, previous models restored: {exc}") from exc
    except RetrainError:
        if created:
            snapshot.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    snap = meta["snapshot"]
    return RetrainResult(
        source=source,
        snapshot={k: snap[k] for k in ("file", "rows_used", "groups_used",
                                       "excluded_num_ctx")},
        previous=previous, new=metrics(meta), backup_dir=str(backup_dir),
        snapshot_path=str(snapshot))
