import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import build_snapshot  # noqa: E402
import train_models  # noqa: E402


def synthetic_export(n_groups: int = 60, seed: int = 0) -> pd.DataFrame:
    """Small export-like frame: one row per group, three models, all num_ctx values."""
    rng = np.random.default_rng(seed)
    models = list(train_models.MODEL_SIZE_B)
    rows = []
    for g in range(n_groups):
        model = models[g % 3]
        size = train_models.MODEL_SIZE_B[model]
        num_ctx = [512, 2048, 8192][(g // 3) % 3]
        rows.append({
            "model": model, "task_type": ["a_no_tool", "b_one_tool"][g % 2],
            "prompt_length": ["short", "long"][(g // 2) % 2], "num_ctx": num_ctx,
            "concurrent_requests": [1, 2, 4][g % 3], "cold_start": g % 2,
            "total_time_s": 5 * size + rng.normal(0, 1),
            "cpu_mean": 50 + rng.normal(0, 5),
            "ollama_ram_peak_mb": 600 * size + num_ctx / 10 + rng.normal(0, 10),
            "gpu_mem_peak_mb": np.nan if g == 0 else 600 + rng.normal(0, 1),
            "group_key": f"g{g}", "success_strict": 1, "pass_number": 1 + g % 2,
            "valid": 1, "task_text": "long text", "final_answer": "answer",
            "tool_call_args": "{}", "run_id": g,
        })
    return pd.DataFrame(rows)


FAST_GRIDS = {  # one small combination each, to keep the test fast
    "RandomForest": {"model__n_estimators": [20], "model__max_depth": [None],
                     "model__min_samples_leaf": [1]},
    "XGBoost": {"model__n_estimators": [20], "model__max_depth": [3],
                "model__learning_rate": [0.1]},
}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    for name, grid in FAST_GRIDS.items():
        mp.setitem(train_models.GRIDS, name, grid)
    tmp = tmp_path_factory.mktemp("train")
    snapshot = tmp / "snapshot.csv"
    build_snapshot.build_snapshot(synthetic_export()).to_csv(snapshot, index=False,
                                                            encoding="utf-8-sig")
    out = tmp / "models"
    meta = train_models.train(snapshot, out, [512])
    mp.undo()
    return out, meta


def test_snapshot_drops_texts_and_invalid_rows():
    df = synthetic_export()
    df.loc[0, "valid"] = 0
    snap = build_snapshot.build_snapshot(df)
    assert list(snap.columns) == build_snapshot.SNAPSHOT_COLUMNS
    assert not {"task_text", "final_answer", "tool_call_args", "run_id"} & set(snap.columns)
    assert len(snap) == len(df) - 1


def test_snapshot_rejects_missing_columns():
    with pytest.raises(ValueError):
        build_snapshot.build_snapshot(synthetic_export().drop(columns=["group_key"]))


def test_writes_models_and_metadata(trained):
    out, meta = trained
    for target in train_models.TARGETS:
        assert (out / f"{target}.joblib").exists()
    saved = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(meta))
    assert set(saved) >= {"snapshot", "features", "training_ranges", "targets", "versions"}
    assert saved["features"]["categorical"] + saved["features"]["numeric"] == \
        train_models.FEATURES
    assert saved["targets"]["cpu_mean"]["range_only"] is True
    assert saved["targets"]["total_time_s"]["range_only"] is False
    for info in saved["targets"].values():
        assert info["algorithm"] in info["candidates"]
        assert {"r2", "mae", "rmse"} <= set(info["cv"])


def test_num_ctx_512_excluded(trained):
    _, meta = trained
    assert meta["snapshot"]["excluded_num_ctx"] == [512]
    assert meta["training_ranges"]["num_ctx"]["values"] == [2048, 8192]
    expected = int((synthetic_export()["num_ctx"] != 512).sum())
    assert meta["snapshot"]["rows_used"] == expected
    assert meta["targets"]["gpu_mem_peak_mb"]["n_rows"] == expected  # NaN row had 512


def test_loaded_model_predicts(trained):
    out, _ = trained
    model = joblib.load(out / "total_time_s.joblib")
    row = pd.DataFrame([{"model": "granite4.1:8b", "task_type": "a_no_tool",
                         "prompt_length": "short", "model_size_b": 8.0, "num_ctx": 2048,
                         "concurrent_requests": 1, "cold_start": 0}])
    assert np.isfinite(model.predict(row[train_models.FEATURES])).all()
