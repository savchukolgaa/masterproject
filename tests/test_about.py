"""About section (#28): architecture diagram and validity limits, translated uk/en."""

import json
import re

import pytest
from fastapi.testclient import TestClient

from app.main import STATIC_DIR, app

# Acceptance items of #28 (docs/design.md section 7).
LIMIT_KEYS = ["about.limit.models", "about.limit.laptop", "about.limit.cpu", "about.limit.gpu"]


@pytest.fixture(scope="module")
def about_html() -> str:
    with TestClient(app) as client:
        html = client.get("/").text
    match = re.search(r'<section id="about".*?</section>', html, re.S)
    assert match, "About section missing"
    return match.group(0)


def load_dict(lang: str) -> dict:
    return json.loads((STATIC_DIR / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))


def test_about_has_diagram(about_html):
    assert "<svg" in about_html and 'role="img"' in about_html
    assert "placeholder.about" not in about_html
    # Every pipeline stage from docs/design.md section 3 is a node.
    for node in ["agent", "monitor", "db", "snapshot", "train", "store", "predictor", "api", "web"]:
        assert f'data-i18n="about.arch.{node}"' in about_html


def test_about_lists_limits(about_html):
    for key in LIMIT_KEYS:
        assert f'data-i18n="{key}"' in about_html


@pytest.mark.parametrize("lang", ["uk", "en"])
def test_about_keys_translated(about_html, lang):
    words = load_dict(lang)
    keys = re.findall(r'data-i18n="([^"]+)"', about_html)
    assert keys
    missing = [k for k in keys if not words.get(k)]
    assert not missing, missing
