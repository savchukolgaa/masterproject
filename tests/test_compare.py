"""Tests for predictor.compare: per-model comparison and recommendation."""

import pytest

from predictor import InvalidInput, compare, load_store, recommend

MODELS = {"granite4.1:3b", "granite4.1:8b", "lfm3:1.7b-q4_K_M"}


@pytest.fixture(scope="module")
def store():
    return load_store()


def by_model(rows):
    return {r["model"]: r for r in rows}


def test_compare_rows(store):
    rows = compare(store)
    assert {r["model"] for r in rows} == MODELS
    assert sum(r["n"] for r in rows) == len(store.runs)
    for r in rows:
        assert r["time_s"]["median"] <= r["time_s"]["p90"]
        assert r["ram_mb"]["median"] <= r["ram_mb"]["p90"]
        assert 0 <= r["strict_success"] <= 1
        assert r["success_per_s"] == pytest.approx(r["strict_success"]
                                                   / r["time_s"]["median"])
    rates = [r["success_per_s"] for r in rows]
    assert rates == sorted(rates, reverse=True)


def test_compare_matches_success_table(store):
    rows = by_model(compare(store))
    s = store.success
    for model, row in rows.items():
        part = s[s["model"] == model]
        expected = (part["rate"] * part["n"]).sum() / part["n"].sum()
        assert row["strict_success"] == pytest.approx(expected)
        assert row["n"] == part["n"].sum()


def test_compare_task_type_filter(store):
    rows = compare(store, task_type="a_no_tool")
    s = store.success[store.success["task_type"] == "a_no_tool"]
    assert sum(r["n"] for r in rows) == s["n"].sum()


def test_compare_unknown_task_type(store):
    with pytest.raises(InvalidInput) as exc:
        compare(store, task_type="z_unknown")
    assert exc.value.errors[0]["code"] == "unknown_value"


def test_recommend_without_constraints_ranks_all(store):
    result = recommend(store)
    assert [r["model"] for r in result["recommended"]] == \
        [r["model"] for r in compare(store)]
    assert result["excluded"] == []


def test_recommend_ram_limit(store):
    rows = by_model(compare(store))
    smallest = min(rows.values(), key=lambda r: r["ram_mb"]["p90"])
    limit = smallest["ram_mb"]["p90"]
    result = recommend(store, max_ram_mb=limit)
    kept = {r["model"] for r in result["recommended"]}
    assert smallest["model"] in kept
    for r in result["recommended"]:
        assert r["ram_mb"]["p90"] <= limit
    for e in result["excluded"]:
        assert e["failed"] == ["max_ram_mb"]
        assert rows[e["model"]]["ram_mb"]["p90"] > limit


def test_recommend_min_success(store):
    result = recommend(store, min_strict_success=0.8)
    assert all(r["strict_success"] >= 0.8 for r in result["recommended"])
    assert result["constraints"]["min_strict_success"] == 0.8


def test_recommend_impossible_constraints(store):
    result = recommend(store, max_ram_mb=1, max_time_s=0.01)
    assert result["recommended"] == []
    assert {e["model"] for e in result["excluded"]} == MODELS
    for e in result["excluded"]:
        assert e["failed"] == ["max_ram_mb", "max_time_s"]


@pytest.mark.parametrize("kwargs,code", [
    ({"min_strict_success": 1.5}, "out_of_range"),
    ({"max_ram_mb": -10}, "out_of_range"),
    ({"max_time_s": 0}, "out_of_range"),
    ({"max_ram_mb": "big"}, "wrong_type"),
    ({"max_time_s": True}, "wrong_type"),
])
def test_recommend_invalid_constraints(store, kwargs, code):
    with pytest.raises(InvalidInput) as exc:
        recommend(store, **kwargs)
    assert exc.value.errors[0]["code"] == code
