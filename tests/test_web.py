"""Static web page (#25): served by FastAPI, uk/en dictionaries complete, no model logic."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import STATIC_DIR, app

SECTIONS = ["calculator", "compare", "recommend", "retrain", "about"]
METADATA = json.loads((Path(__file__).resolve().parents[1] / "models" / "metadata.json")
                      .read_text(encoding="utf-8"))
# Codes the predictor emits (src/predictor/predict.py, src/predictor/validation.py).
WARNING_CODES = ["interpolated", "range_only", "near_constant", "no_success_data", "few_runs",
                 "no_explanation"]
ERROR_CODES = ["missing", "unknown_field", "wrong_type", "unseen_model", "unknown_value",
               "excluded_value", "out_of_range"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def load_dict(lang: str) -> dict:
    return json.loads((STATIC_DIR / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))


def page_js() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in (STATIC_DIR / "js").glob("*.js")}


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    for section in SECTIONS:
        assert f'id="{section}"' in r.text
        assert f'href="#{section}"' in r.text
    assert 'data-lang="uk"' in r.text and 'data-lang="en"' in r.text


def test_index_not_in_api_schema(client):
    assert "/" not in client.get("/openapi.json").json()["paths"]


@pytest.mark.parametrize("path", ["/static/css/style.css", "/static/js/app.js",
                                  "/static/js/calculator.js",
                                  "/static/js/compare.js", "/static/vendor/chart.umd.min.js",
                                  "/static/i18n/uk.json", "/static/i18n/en.json"])
def test_static_files_served(client, path):
    assert client.get(path).status_code == 200


def test_dictionaries_have_same_keys():
    uk, en = load_dict("uk"), load_dict("en")
    assert set(uk) == set(en)
    assert all(isinstance(v, str) and v for v in [*uk.values(), *en.values()])


def test_every_page_key_translated():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    keys = set(re.findall(r'data-i18n="([^"]+)"', html))
    for js in page_js().values():  # t("key") / i18n.t("key") with a literal key
        keys |= set(re.findall(r'\bt\("([a-z_]+\.[A-Za-z0-9_.%]+)"', js))
    assert keys
    for lang in ("uk", "en"):
        missing = keys - set(load_dict(lang))
        assert not missing, f"{lang}: {sorted(missing)}"


def test_codes_values_and_targets_translated():
    ranges = METADATA["training_ranges"]
    needed = {f"warn.{c}" for c in WARNING_CODES} | {f"err.{c}" for c in ERROR_CODES}
    needed |= {f"opt.task_type.{v}" for v in ranges["task_type"]["values"]}
    needed |= {f"opt.prompt_length.{v}" for v in ranges["prompt_length"]["values"]}
    needed |= {f"target.{t}" for t in METADATA["targets"]}
    for lang in ("uk", "en"):
        missing = needed - set(load_dict(lang))
        assert not missing, f"{lang}: {sorted(missing)}"


def test_no_model_logic_in_page():
    """The page renders /meta and /predict; ranges and models are never hard-coded."""
    banned = re.compile(r"joblib|sklearn|xgboost|predict_proba|\b2048\b|\b8192\b|granite|lfm3")
    for name, js in page_js().items():
        assert not banned.search(js), f"{name}: {banned.search(js).group()}"
    assert "/predict" in page_js()["api.js"] and "/meta" in page_js()["api.js"]


def test_compare_and_recommend_wired():
    """#26: both sections have markup, a module and translated constraint names."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="cmp-table"' in html and 'id="rec-form"' in html and 'id="rec-none"' in html
    assert "placeholder.compare" not in html and "placeholder.recommend" not in html
    js = page_js()
    assert "/compare" in js["api.js"] and "/recommend" in js["api.js"]
    assert "initCompare" in js["app.js"] and "initRecommend" in js["app.js"]
    needed = {f"rec.failed.{c}" for c in ("max_ram_mb", "max_time_s", "min_strict_success")}
    needed |= {"rec.err.out_of_range", "rec.err.wrong_type", "rec.none"}
    for lang in ("uk", "en"):
        missing = needed - set(load_dict(lang))
        assert not missing, f"{lang}: {sorted(missing)}"


def test_shap_chart_on_page(client):
    """#27: the calculator has a SHAP card fed by `explanation` from /predict."""
    assert 'id="shap-card"' in client.get("/").text
    js = page_js()["calculator.js"]
    assert "explanation" in js and "renderShap" in js
    for lang in ("uk", "en"):
        assert {"shap.title", "shap.caption", "shap.other", "opt.yes", "opt.no",
                "field.model_size_b"} <= set(load_dict(lang))
