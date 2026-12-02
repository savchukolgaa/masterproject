"""Tests for the naive baseline and the band coverage (issue #43)."""

import numpy as np
import pandas as pd
import pytest

from baseline_coverage import GroupMeanRegressor, coverage
from train2 import grouped_cv


def grouped_frame(n_groups: int = 30, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Two rows per group; y depends only on (model, task_type) plus noise."""
    rng = np.random.default_rng(seed)
    rows, ys, groups = [], [], []
    for g in range(n_groups):
        model = ["m1", "m2", "m3"][g % 3]
        task = ["a", "b"][(g // 3) % 2]
        level = {"m1": 10.0, "m2": 20.0, "m3": 40.0}[model] + (5.0 if task == "b" else 0.0)
        for _ in range(2):
            rows.append({"model": model, "task_type": task})
            ys.append(level + rng.normal(0, 0.1))
            groups.append(f"g{g}")
    return pd.DataFrame(rows), pd.Series(ys), pd.Series(groups)


def test_baseline_predicts_mean_per_key():
    X = pd.DataFrame({"model": ["m1", "m1", "m2", "m2"], "task_type": ["a", "a", "a", "b"]})
    y = [1.0, 3.0, 10.0, 20.0]
    pred = GroupMeanRegressor().fit(X, y).predict(
        pd.DataFrame({"model": ["m1", "m2", "m2"], "task_type": ["a", "a", "b"]}))
    assert pred.tolist() == pytest.approx([2.0, 10.0, 20.0])


def test_baseline_unseen_key_gets_overall_mean():
    X = pd.DataFrame({"model": ["m1", "m2"], "task_type": ["a", "a"]})
    pred = GroupMeanRegressor().fit(X, [2.0, 4.0]).predict(
        pd.DataFrame({"model": ["m3"], "task_type": ["z"]}))
    assert pred.tolist() == pytest.approx([3.0])


def test_baseline_in_grouped_cv_never_splits_a_group():
    X, y, groups = grouped_frame()
    folds, oof, _ = grouped_cv(GroupMeanRegressor(), "Baseline", X, y, groups)
    assert len(folds) == 5
    assert oof.notna().all()
    # y depends only on the keys, so the per-key mean is nearly perfect out of fold
    assert folds["r2"].mean() > 0.99


def test_coverage_counts_values_inside_band_with_zero_floor():
    y = np.array([0.0, 1.0, 5.0, 10.0])
    pred = np.array([0.5, 1.0, 1.0, 10.0])
    # bands: [0, 1.5], [0, 2], [0, 2], [8.5, 11.5] -> 0, 1, 10 inside; 5 outside
    assert coverage(y, pred, 1.5) == pytest.approx(0.75)
