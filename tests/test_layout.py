"""Smoke test for the repository layout of the prediction app."""

from pathlib import Path

import predictor

ROOT = Path(__file__).resolve().parent.parent


def test_predictor_importable():
    assert predictor.__doc__


def test_layout_folders_exist():
    for name in ("app", "models", "tests", "data_snapshots", "src/predictor"):
        assert (ROOT / name).is_dir(), name
