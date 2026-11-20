"""POST /retrain through TestClient, on a copy of models/ in a temporary dir."""

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import retrain
import train_models
from app.main import app
from tests.test_retrain import INVALID_UPLOADS, snapshot_bytes
from tests.test_train_models import FAST_GRIDS

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api_retrain")
    shutil.copytree(ROOT / "models", tmp / "models",
                    ignore=shutil.ignore_patterns(retrain.STAGING_NAME))
    mp = pytest.MonkeyPatch()
    mp.setenv("MODELS_DIR", str(tmp / "models"))
    mp.setenv("BACKUP_DIR", str(tmp / "backup"))
    mp.setenv("SNAPSHOT_DIR", str(tmp / "snapshots"))
    for name, grid in FAST_GRIDS.items():
        mp.setitem(train_models.GRIDS, name, grid)
    with TestClient(app) as c:
        yield c
    mp.undo()


def upload(client, data: bytes):
    return client.post("/retrain", files={"file": ("snapshot.csv", data, "text/csv")})


def test_retrain_route_in_openapi(client):
    assert "/retrain" in client.get("/openapi.json").json()["paths"]


@pytest.mark.parametrize("name", ["missing column", "unknown model", "not a csv"])
def test_wrong_schema_returns_422_and_keeps_models(client, name):
    meta_before = client.get("/meta").json()
    r = upload(client, INVALID_UPLOADS[name][0])
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail and all(d["loc"] == ["body", "file"] and d["msg"] for d in detail)
    assert client.get("/meta").json() == meta_before


def test_busy_returns_409(client):
    assert retrain._LOCK.acquire(blocking=False)
    try:
        assert upload(client, snapshot_bytes()).status_code == 409
    finally:
        retrain._LOCK.release()


def test_valid_upload_returns_new_metrics_and_reloads_models(client):
    before = client.get("/meta").json()
    r = upload(client, snapshot_bytes(seed=5))
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["source"] == "upload"
    assert set(data["new"]) == set(train_models.TARGETS)
    assert data["previous"]["total_time_s"]["r2"] == before["targets"]["total_time_s"]["r2"]
    assert "snapshot_path" not in data and "backup_dir" not in data

    meta = client.get("/meta").json()  # the API now serves the new models
    assert meta["snapshot"]["file"] == data["snapshot"]["file"]
    assert meta["snapshot"]["file"].startswith("uploaded_")
    assert meta["snapshot"]["groups_used"] == 60
    assert meta["training_ranges"]["prompt_length"]["values"] == ["long", "short"]

    body = {"model": "granite4.1:8b", "task_type": "b_one_tool", "prompt_length": "short",
            "num_ctx": 2048, "concurrent_requests": 1, "cold_start": 0}
    assert client.post("/predict", json=body).status_code == 200
