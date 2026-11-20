"""Guarded retraining: valid uploads replace the models, invalid ones change nothing."""

import json
import shutil

import pytest

import build_snapshot
import retrain
import train_models
from tests.test_train_models import FAST_GRIDS, synthetic_export


def snapshot_bytes(seed: int = 0, n_groups: int = 90) -> bytes:
    """Valid snapshot CSV: 60 groups after num_ctx 512 is excluded."""
    df = build_snapshot.build_snapshot(synthetic_export(n_groups, seed))
    return df.to_csv(index=False).encode("utf-8-sig")


def dir_bytes(path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(path.iterdir()) if p.is_file()}


def paths(root) -> dict:
    return {"models_dir": root / "models", "backup_dir": root / "backup",
            "snapshot_dir": root / "snapshots"}


@pytest.fixture(scope="module")
def fast_grids():
    mp = pytest.MonkeyPatch()
    for name, grid in FAST_GRIDS.items():
        mp.setitem(train_models.GRIDS, name, grid)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def two_retrains(tmp_path_factory, fast_grids):
    """First retrain creates the live models, the second replaces them."""
    root = tmp_path_factory.mktemp("retrain")
    first = retrain.retrain(snapshot_bytes(seed=0), **paths(root))
    first_meta = dir_bytes(root / "models")["metadata.json"]
    second = retrain.retrain(snapshot_bytes(seed=1), **paths(root))
    return root, first, second, first_meta


@pytest.fixture
def live(tmp_path, two_retrains):
    """A fresh copy of trained live models for tests that must leave them unchanged."""
    root = two_retrains[0]
    shutil.copytree(root / "models", tmp_path / "models")
    shutil.copytree(root / "snapshots", tmp_path / "snapshots")
    return tmp_path


def test_valid_upload_returns_new_metrics(two_retrains):
    _, first, second, _ = two_retrains
    assert first.source == "upload" and first.previous is None
    result = second.to_dict()
    json.dumps(result)
    assert set(result["new"]) == set(train_models.TARGETS)
    for info in result["new"].values():
        assert {"algorithm", "r2", "mae", "rmse", "n_rows", "range_only"} <= set(info)
    assert result["previous"] == first.new
    assert result["snapshot"]["groups_used"] == 60
    assert result["snapshot"]["excluded_num_ctx"] == [512]


def test_valid_upload_replaces_models_and_keeps_backup(two_retrains):
    root, _, second, first_meta = two_retrains
    live_meta = json.loads((root / "models" / "metadata.json").read_text(encoding="utf-8"))
    assert live_meta["snapshot"]["file"] == second.snapshot["file"]
    assert (root / "snapshots" / second.snapshot["file"]).exists()
    assert (root / "backup" / "metadata.json").read_bytes() == first_meta
    assert {f"{t}.joblib" for t in train_models.TARGETS} <= set(dir_bytes(root / "backup"))
    assert not (root / "models" / retrain.STAGING_NAME).exists()


def bad_upload(change) -> bytes:
    df = build_snapshot.build_snapshot(synthetic_export(90, 0))
    df = change(df)
    return df.to_csv(index=False).encode("utf-8-sig")


def set_cell(col, value):
    def change(df):
        df[col] = df[col].astype(object)
        df.loc[0, col] = value
        return df
    return change


INVALID_UPLOADS = {
    "missing column": (bad_upload(lambda df: df.drop(columns=["cpu_mean"])), "missing"),
    "extra text column": (bad_upload(lambda df: df.assign(task_text="x")), "unexpected"),
    "unknown model": (bad_upload(set_cell("model", "llama3:70b")), "unknown model"),
    "bad task_type": (bad_upload(set_cell("task_type", "d_agentic")), "unknown task_type"),
    "negative target": (bad_upload(set_cell("total_time_s", -1.0)), "total_time_s"),
    "non-integer num_ctx": (bad_upload(set_cell("num_ctx", 2048.5)), "num_ctx"),
    "too few groups": (snapshot_bytes(n_groups=30), "too few groups"),
    "not a csv": (b"\x00\x01\x02 binary \xff\xfe", ""),
    "empty file": (b"", "empty"),
}


@pytest.mark.parametrize("name", INVALID_UPLOADS)
def test_invalid_upload_is_rejected_and_models_unchanged(live, name):
    data, message = INVALID_UPLOADS[name]
    before = dir_bytes(live / "models")
    with pytest.raises(retrain.SchemaError) as exc:
        retrain.retrain(data, **paths(live))
    assert message in str(exc.value)
    assert dir_bytes(live / "models") == before
    assert not (live / "backup").exists()


def test_oversized_upload_is_rejected():
    with pytest.raises(retrain.SchemaError, match="larger than"):
        retrain.read_upload(b"x" * 2048, max_mb=0.001)


def test_default_snapshot_passes_validation():
    import pandas as pd
    df = pd.read_csv(retrain.DEFAULT_SNAPSHOT, encoding="utf-8-sig")
    assert retrain.validate_snapshot(df) == []


def test_training_failure_keeps_previous_models(live, monkeypatch):
    before = dir_bytes(live / "models")
    snapshots_before = set(dir_bytes(live / "snapshots"))

    def boom(*args, **kwargs):
        raise RuntimeError("boom")
    monkeypatch.setattr(train_models, "train", boom)
    with pytest.raises(retrain.RetrainError, match="previous models kept"):
        retrain.retrain(snapshot_bytes(seed=2), **paths(live))
    assert dir_bytes(live / "models") == before
    assert not (live / "models" / retrain.STAGING_NAME).exists()
    assert set(dir_bytes(live / "snapshots")) == snapshots_before


def test_smoke_check_failure_keeps_previous_models(live, monkeypatch, fast_grids):
    before = dir_bytes(live / "models")

    def bad_check(*args):
        raise retrain.RetrainError("total_time_s prediction is not finite")
    monkeypatch.setattr(retrain, "smoke_check", bad_check)
    with pytest.raises(retrain.RetrainError, match="not finite"):
        retrain.retrain(snapshot_bytes(seed=3), **paths(live))
    assert dir_bytes(live / "models") == before


def test_swap_failure_restores_backup(live, monkeypatch, fast_grids):
    before = dir_bytes(live / "models")

    def half_swap(staging, models_dir):
        meta = retrain.load_metadata(staging)
        first = next(iter(meta["targets"].values()))["file"]
        shutil.copy2(staging / first, models_dir / first)  # one file replaced, then fail
        raise OSError("disk full")
    monkeypatch.setattr(retrain, "swap_in", half_swap)
    with pytest.raises(retrain.RetrainError, match="restored"):
        retrain.retrain(snapshot_bytes(seed=4), **paths(live))
    assert dir_bytes(live / "models") == before


def test_second_retrain_while_busy(live):
    assert retrain._LOCK.acquire(blocking=False)
    try:
        with pytest.raises(retrain.RetrainBusy):
            retrain.retrain(snapshot_bytes(), **paths(live))
    finally:
        retrain._LOCK.release()
