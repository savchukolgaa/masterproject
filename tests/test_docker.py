"""Checks for the Docker packaging that run without Docker.

- `.dockerignore` keeps private and bulky data out of the image (no *.db, logs, exports).
- `requirements-app.txt` pins the ML libraries to the versions the models were trained with.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _rules():
    rules = []
    for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        pattern = line.lstrip("!").strip("/")
        regex = re.escape(pattern).replace(r"\*\*/", "(?:.*/)?").replace(r"\*\*", ".*")
        regex = regex.replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
        rules.append((re.compile(regex), negate))
    return rules


def _excluded(path: str) -> bool:
    """Docker semantics: the last matching rule wins; a rule on a folder covers its files."""
    parts = path.split("/")
    candidates = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
    excluded = False
    for regex, negate in _rules():
        if any(regex.fullmatch(c) for c in candidates):
            excluded = not negate
    return excluded


@pytest.mark.parametrize("path", [
    "results/benchmark.db",
    "results/logs/experiment_2_granite8b.log",
    "results/exports/experiment_2_granite8b.csv",
    "results/backups/models_previous/metadata.json",
    "data/raw.csv",
    "masterprosses.md",
    "requirements_documents/spec.docx",
    "thesis/chapter1.md",
    "venv/Scripts/python.exe",
    "src/stray.db",
    "src/__pycache__/train.cpython-310.pyc",
    "models/.staging/metadata.json",
    "data_snapshots/uploaded_abc123.csv",
    ".git/config",
])
def test_private_and_bulky_files_excluded(path):
    assert _excluded(path), path


@pytest.mark.parametrize("path", [
    "requirements-app.txt",
    "app/main.py",
    "app/static/index.html",
    "src/predictor/predict.py",
    "src/train_models.py",
    "models/metadata.json",
    "models/total_time_s.joblib",
    "data_snapshots/experiment_2_snapshot.csv",
])
def test_app_files_included(path):
    assert not _excluded(path), path


def test_ml_pins_match_model_metadata():
    pins = {}
    for line in (ROOT / "requirements-app.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, version = line.split("==")
            pins[name.strip().lower()] = version.strip()
    versions = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))["versions"]
    for package, version in versions.items():
        if package == "python":
            continue
        pinned = pins.get(package) or pins.get(f"{package}-cpu")
        assert pinned == version, f"{package}: pinned {pinned}, models trained with {version}"


def test_dockerfile_python_matches_metadata():
    versions = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))["versions"]
    major_minor = ".".join(versions["python"].split(".")[:2])
    assert f"FROM python:{major_minor}-slim" in (ROOT / "Dockerfile").read_text(encoding="utf-8")
