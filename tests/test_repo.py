"""Repository consistency: figures named in the thesis exist, README links resolve."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGURE = re.compile(r"\b\d+_[\w.-]+?\.png\b")
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def thesis_figures():
    names = set()
    for md in (ROOT / "thesis").glob("*.md"):
        names.update(FIGURE.findall(md.read_text(encoding="utf-8")))
    return names


def test_thesis_references_figures():
    assert thesis_figures(), "no figure names found in thesis/*.md"


def test_every_thesis_figure_is_in_results_figures():
    missing = sorted(n for n in thesis_figures()
                     if not (ROOT / "results" / "figures" / n).is_file())
    assert not missing, f"figures named in thesis/ but missing: {missing}"


def test_readme_relative_links_exist():
    for readme in (ROOT / "README.md", ROOT / "app" / "README.md"):
        text = readme.read_text(encoding="utf-8")
        broken = [link for link in LINK.findall(text)
                  if not link.startswith(("http://", "https://", "mailto:"))
                  and not (readme.parent / link).exists()]
        assert not broken, f"{readme.relative_to(ROOT)}: broken links {broken}"
