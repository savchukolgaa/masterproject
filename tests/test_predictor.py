import json
from pathlib import Path

import pandas as pd
import pytest

from predictor import Config, InvalidInput, load_store, predict, validate

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "data_snapshots" / "experiment_2_snapshot.csv"

BASE = dict(model="granite4.1:8b", task_type="b_one_tool", prompt_length="medium",
            num_ctx=2048, concurrent_requests=1, cold_start=0)


@pytest.fixture(scope="module")
def store():
    return load_store()


def codes(issues):
    return {i["code"] for i in issues}


def test_store_loads_all_targets(store):
    assert set(store.models) == {"total_time_s", "ollama_ram_peak_mb", "gpu_mem_peak_mb",
                                 "cpu_mean"}
    assert len(store.success) == 9  # 3 models x 3 task types


def test_normal_prediction(store):
    result = predict(store, Config(**BASE))
    assert set(result.targets) == set(store.models)
    for name, t in result.targets.items():
        assert t.low <= t.high
        if t.value is not None:
            assert t.low <= t.value <= t.high
        assert t.low >= 0
    cpu = result.targets["cpu_mean"]
    assert cpu.range_only and cpu.value is None
    assert 0 <= result.strict_success.rate <= 1
    assert result.strict_success.n > 0
    assert {"range_only", "near_constant"} <= codes(result.warnings)
    assert "interpolated" not in codes(result.warnings)
    json.dumps(result.to_dict())  # plain JSON types only



def test_explanations_add_up_to_prediction(store):
    result = predict(store, BASE)
    for name in ("total_time_s", "ollama_ram_peak_mb", "gpu_mem_peak_mb"):
        t = result.targets[name]
        total = t.explanation.base_value + sum(f.contribution for f in t.explanation.features)
        assert total == pytest.approx(t.value, rel=1e-4, abs=1e-3), name
    assert result.targets["cpu_mean"].explanation is None  # range only: value stays hidden
    assert "no_explanation" not in codes(result.warnings)

def test_accepts_mapping_and_bool_cold_start(store):
    a = predict(store, BASE).to_dict()
    b = predict(store, {**BASE, "cold_start": False}).to_dict()
    assert a == b


def test_prediction_close_to_measured_mean(store):
    df = pd.read_csv(SNAPSHOT, encoding="utf-8-sig")
    mask = (df[list(BASE)] == pd.Series(BASE)).all(axis=1)
    measured = df.loc[mask, "total_time_s"].mean()
    t = predict(store, BASE).targets["total_time_s"]
    assert abs(t.value - measured) <= 2 * t.mae


def test_strict_success_matches_snapshot(store):
    df = pd.read_csv(SNAPSHOT, encoding="utf-8-sig")
    df = df[(df["num_ctx"] != 512) & (df["model"] == BASE["model"])
            & (df["task_type"] == BASE["task_type"])]
    s = predict(store, BASE).strict_success
    assert s.rate == pytest.approx(df["success_strict"].mean())
    assert s.n == len(df)


def test_interpolated_value_is_flagged(store):
    result = predict(store, {**BASE, "num_ctx": 4096})
    flagged = [w for w in result.warnings if w["code"] == "interpolated"]
    assert [w["field"] for w in flagged] == ["num_ctx"]


@pytest.mark.parametrize("change, code", [
    ({"model": "llama3:70b"}, "unseen_model"),
    ({"task_type": "d_unknown"}, "unknown_value"),
    ({"num_ctx": 512}, "excluded_value"),
    ({"num_ctx": 16384}, "out_of_range"),
    ({"num_ctx": 1024}, "out_of_range"),
    ({"concurrent_requests": 8}, "out_of_range"),
    ({"cold_start": 2}, "out_of_range"),
    ({"num_ctx": "2048"}, "wrong_type"),
    ({"concurrent_requests": True}, "wrong_type"),
    ({"model": None}, "missing"),
    ({"extra": 1}, "unknown_field"),
])
def test_rejected_inputs(store, change, code):
    with pytest.raises(InvalidInput) as exc:
        predict(store, {**BASE, **change})
    assert code in codes(exc.value.errors)


def test_missing_field_rejected(store):
    config = dict(BASE)
    del config["prompt_length"]
    with pytest.raises(InvalidInput) as exc:
        predict(store, config)
    assert exc.value.errors[0]["field"] == "prompt_length"


def test_validate_without_predicting(store):
    errors, warnings = validate({**BASE, "model": "llama3:70b", "concurrent_requests": 3},
                                store.metadata)
    assert codes(errors) == {"unseen_model"}
    assert codes(warnings) == {"interpolated"}


def test_no_web_framework_imported():
    src = ROOT / "src" / "predictor"
    text = "".join(p.read_text(encoding="utf-8") for p in src.glob("*.py"))
    for name in ("fastapi", "streamlit", "flask"):
        assert f"import {name}" not in text
