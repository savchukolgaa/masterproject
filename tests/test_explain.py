"""Tests of per-prediction TreeSHAP explanations over the real models/."""

from dataclasses import replace

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from predictor import load_store, predict
from predictor.explain import column_features, explain_target
from predictor.predict import feature_row

BASE = {"model": "granite4.1:8b", "task_type": "b_one_tool", "prompt_length": "medium",
        "num_ctx": 2048, "concurrent_requests": 1, "cold_start": 0}
CONFIGS = [
    BASE,
    {**BASE, "model": "lfm3:1.7b-q4_K_M", "task_type": "a_no_tool", "prompt_length": "short"},
    {**BASE, "model": "granite4.1:3b", "task_type": "c_multi_tool", "prompt_length": "long",
     "num_ctx": 3000, "concurrent_requests": 2, "cold_start": 1},  # interpolated num_ctx
]


@pytest.fixture(scope="module")
def store():
    return load_store()


def all_features(metadata):
    return set(metadata["features"]["categorical"] + metadata["features"]["numeric"])


@pytest.mark.parametrize("config", CONFIGS, ids=["base", "small", "interpolated"])
def test_contributions_plus_base_equal_prediction(store, config):
    X = feature_row(config, store.metadata)
    for name, pipe in store.models.items():
        explanation = explain_target(pipe, X, store.metadata)
        total = explanation.base_value + sum(f.contribution for f in explanation.features)
        assert total == pytest.approx(float(pipe.predict(X)[0]), rel=1e-4, abs=1e-3), name


def test_original_features_only_and_sorted(store):
    X = feature_row(BASE, store.metadata)
    explanation = explain_target(store.models["total_time_s"], X, store.metadata)
    names = [f.feature for f in explanation.features]
    assert len(names) == len(set(names))
    assert set(names) == all_features(store.metadata)
    assert not any("__" in n for n in names)
    sizes = [abs(f.contribution) for f in explanation.features]
    assert sizes == sorted(sizes, reverse=True)
    values = {f.feature: f.value for f in explanation.features}
    assert values["model"] == "granite4.1:8b" and values["num_ctx"] == 2048


def test_model_size_b_not_merged_into_model():
    columns = ["cat__model_a", "cat__model_b", "cat__task_type_x", "num__model_size_b"]
    assert column_features(columns, ["model", "task_type"], ["model_size_b"]) == [
        "model", "model", "task_type", "model_size_b"]


def linear_pipeline(store):
    X = pd.concat([feature_row(c, store.metadata) for c in CONFIGS], ignore_index=True)
    features = store.metadata["features"]
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), features["categorical"]),
            ("num", "passthrough", features["numeric"])])),
        ("model", LinearRegression()),
    ]).fit(X, [1.0, 2.0, 3.0])
    return pipe, X


def test_non_xgboost_pipeline_returns_none(store):
    pipe, X = linear_pipeline(store)
    assert explain_target(pipe, X.iloc[[0]], store.metadata) is None


def test_predict_warns_when_model_has_no_treeshap(store):
    pipe, _ = linear_pipeline(store)
    retrained = replace(store, models={**store.models, "total_time_s": pipe})
    result = predict(retrained, BASE)
    assert result.targets["total_time_s"].explanation is None
    assert result.targets["total_time_s"].value is not None
    no_expl = [w for w in result.warnings if w["code"] == "no_explanation"]
    assert [w["field"] for w in no_expl] == ["total_time_s"]
