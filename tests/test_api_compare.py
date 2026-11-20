"""API tests for GET /compare and POST /recommend over the real models/ and snapshot."""

import pytest
from fastapi.testclient import TestClient

from app.compare_routes import EXAMPLE_RECOMMEND
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_compare(client):
    r = client.get("/compare")
    assert r.status_code == 200
    data = r.json()
    assert data["source"] == "snapshot" and data["task_type"] is None
    assert len(data["models"]) == 3
    row = data["models"][0]
    assert {"model", "n", "strict_success", "time_s", "ram_mb", "success_per_s"} <= set(row)
    assert row["time_s"]["median"] <= row["time_s"]["p90"]


def test_compare_task_type(client):
    all_n = sum(m["n"] for m in client.get("/compare").json()["models"])
    r = client.get("/compare", params={"task_type": "a_no_tool"})
    assert r.status_code == 200
    assert r.json()["task_type"] == "a_no_tool"
    assert 0 < sum(m["n"] for m in r.json()["models"]) < all_n


def test_compare_unknown_task_type(client):
    r = client.get("/compare", params={"task_type": "z_unknown"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "unknown_value"


def test_recommend_example(client):
    r = client.post("/recommend", json=EXAMPLE_RECOMMEND)
    assert r.status_code == 200
    data = r.json()
    assert data["source"] == "snapshot"
    for m in data["recommended"]:
        assert m["ram_mb"]["p90"] <= 4000 and m["time_s"]["p90"] <= 60
        assert m["strict_success"] >= 0.8
    assert len(data["recommended"]) + len(data["excluded"]) == 3


def test_recommend_no_constraints(client):
    r = client.post("/recommend", json={})
    assert r.status_code == 200
    assert len(r.json()["recommended"]) == 3


def test_recommend_empty_result(client):
    r = client.post("/recommend", json={"max_ram_mb": 1})
    assert r.status_code == 200
    data = r.json()
    assert data["recommended"] == []
    assert all(e["failed"] == ["max_ram_mb"] for e in data["excluded"])
    assert len(data["excluded"]) == 3


@pytest.mark.parametrize("body,err_type", [
    ({"min_strict_success": 2}, "out_of_range"),
    ({"max_ram_mb": -1}, "out_of_range"),
    ({"task_type": "z_unknown"}, "unknown_value"),
    ({"max_ram_mb": "4000"}, None),   # pydantic: strings are not numbers
    ({"max_gpu_mb": 100}, None),      # pydantic: unknown field
])
def test_recommend_invalid(client, body, err_type):
    r = client.post("/recommend", json=body)
    assert r.status_code == 422
    if err_type:
        assert r.json()["detail"][0]["type"] == err_type


def test_openapi_lists_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "get" in paths["/compare"] and "post" in paths["/recommend"]
