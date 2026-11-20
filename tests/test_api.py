"""API tests with FastAPI TestClient over the real models/ and snapshot."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import EXAMPLE_REQUEST


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan: models are loaded once
        yield c


def post(client, **changes):
    body = {**EXAMPLE_REQUEST, **changes}
    return client.post("/predict", json=body)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok" and data["models_loaded"]
    assert set(data["targets"]) == {"total_time_s", "ollama_ram_peak_mb",
                                    "gpu_mem_peak_mb", "cpu_mean"}


def test_meta(client):
    r = client.get("/meta")
    assert r.status_code == 200
    data = r.json()
    assert len(data["models"]) == 3
    assert data["training_ranges"]["num_ctx"]["min"] == 2048
    assert data["training_ranges"]["num_ctx"]["max"] == 8192
    assert data["targets"]["cpu_mean"]["range_only"] is True
    assert data["targets"]["total_time_s"]["unit"] == "s"
    assert data["snapshot"]["excluded_num_ctx"] == [512]
    assert "scikit-learn" in data["versions"]


def test_predict_valid(client):
    r = post(client)
    assert r.status_code == 200
    data = r.json()
    assert len(data["targets"]) == 4
    for name, t in data["targets"].items():
        assert t["low"] <= t["high"], name
        if t["value"] is not None:
            assert t["low"] <= t["value"] <= t["high"], name
    assert data["targets"]["cpu_mean"]["value"] is None
    assert 0.0 <= data["strict_success"]["rate"] <= 1.0
    codes = {w["code"] for w in data["warnings"]}
    assert {"range_only", "near_constant"} <= codes



def test_predict_explanations(client):
    data = post(client).json()
    for name in ("total_time_s", "ollama_ram_peak_mb", "gpu_mem_peak_mb"):
        expl = data["targets"][name]["explanation"]
        assert len(expl["features"]) == 7, name
        total = expl["base_value"] + sum(f["contribution"] for f in expl["features"])
        assert total == pytest.approx(data["targets"][name]["value"], rel=1e-4, abs=1e-3)
        values = {f["feature"]: f["value"] for f in expl["features"]}
        assert values["model"] == "granite4.1:8b" and values["num_ctx"] == 2048
    assert data["targets"]["cpu_mean"]["explanation"] is None


def test_openapi_has_explanation_schema(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    assert "explanation" in schemas["TargetOut"]["properties"]
    assert {"base_value", "features"} <= set(schemas["ExplanationOut"]["properties"])

def test_predict_cold_start_bool(client):
    assert post(client, cold_start=True).status_code == 200


def test_predict_interpolated_warning(client):
    r = post(client, num_ctx=4096)
    assert r.status_code == 200
    assert any(w["code"] == "interpolated" and w["field"] == "num_ctx"
               for w in r.json()["warnings"])


@pytest.mark.parametrize("changes, field", [
    ({"model": "llama3:70b"}, "model"),
    ({"num_ctx": 512}, "num_ctx"),
    ({"num_ctx": 16384}, "num_ctx"),
    ({"concurrent_requests": 8}, "concurrent_requests"),
    ({"cold_start": 2}, "cold_start"),
    ({"num_ctx": "big"}, "num_ctx"),
    ({"num_ctx": "2048"}, "num_ctx"),
    ({"model_size_b": 3.0}, "model_size_b"),
])
def test_predict_invalid(client, changes, field):
    r = post(client, **changes)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert any(d["loc"][:2] == ["body", field] and d["msg"] for d in detail), detail


def test_predict_missing_field(client):
    body = {k: v for k, v in EXAMPLE_REQUEST.items() if k != "task_type"}
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert any(d["loc"] == ["body", "task_type"] for d in r.json()["detail"])


def test_openapi_lists_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/meta", "/predict"} <= set(paths)
