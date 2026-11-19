# Plan: #21 Set up repository layout for the prediction app

Status: Planned
Issue: #21
Branch: feature/21-repository-layout

## Goal
Create the folder structure for the prediction system so later issues have fixed places
for code, models, tests and data. Existing measurement code stays where it is.

## Approach
- Depends on #20 (`docs/design.md`, still open). The layout follows its sections 3, 5 and 8:
  `app/` (FastAPI + static web page), `src/predictor/` (pure prediction core),
  `models/` (joblib + metadata JSON), `tests/` (pytest), `data_snapshots/`
  (aggregated CSV, long text columns removed).
- `src/` stays a flat folder of scripts that import each other by module name
  (e.g. `src/collect.py:53` `from agent import ...`). Do not add `src/__init__.py`
  and do not move any file; only add the `src/predictor/` package.
- pytest must collect only `tests/`: `src/benchmark_test.py` matches pytest's default
  `*_test.py` pattern and imports `ollama` and `db` (`src/benchmark_test.py:12`),
  so a bare `pytest` run would try to import measurement code.
- `tests/` imports the predictor as `from predictor import ...` via `pythonpath = ["src"]`
  in the pytest config.
- Config in a new minimal `pyproject.toml` (`[tool.pytest.ini_options]` only), no packaging.
- `.gitignore` (`.gitignore:3-10`) already excludes `*.db`, `results/logs/`,
  `results/exports/`, `data/`, `results/*.csv`. `data_snapshots/*.csv` is not matched,
  so snapshots can be committed as the design requires.

## Steps
- [ ] 1. Add `src/predictor/__init__.py` with a one-line module docstring
  ("Prediction core: pure functions, no web code"). Check: `python -c "import sys; sys.path.insert(0,'src'); import predictor"`.
- [ ] 2. Add `app/README.md`: FastAPI app and static page (uk/en) live here; no model logic,
  calls `predictor` only (design.md section 3).
- [ ] 3. Add `models/README.md`: trained models (`*.joblib`) plus metadata JSON
  (metrics, training ranges, feature list, versions), written by the training pipeline.
- [ ] 4. Add `data_snapshots/README.md`: aggregated snapshot CSV only, long text columns
  removed, never raw `benchmark.db` or exports.
- [ ] 5. Add `tests/__init__.py` (empty) and `tests/test_layout.py` with one smoke test
  that `import predictor` works and the folders above exist. Keeps "empty suite passes"
  meaningful (pytest exits 5 when no tests are collected).
- [ ] 6. Add `pyproject.toml`:
  ```toml
  [tool.pytest.ini_options]
  testpaths = ["tests"]
  pythonpath = ["src"]
  ```
- [ ] 7. Add `pytest` to `requirements.txt`.
- [ ] 8. `.gitignore`: add `.pytest_cache/`; confirm `*.db`, logs and exports lines are unchanged.
- [ ] 9. Update the "Project Structure" block in `README.md` with the new folders
  (one line each).

## Verification
- `pip install pytest` then `python -m pytest` from the repo root: 1 test passes,
  `src/benchmark_test.py` is not collected.
- `git check-ignore -v results/logs/x.log results/exports/x.csv foo.db` all report a rule;
  `git check-ignore data_snapshots/x.csv` reports nothing.
- `git status` shows only the new/changed files listed above.

## Open questions
- #20 is still open (no `docs/design.md` on main) - implement this layout anyway following
  the issue text; the README links to `docs/design.md` will resolve once #20 merges.
- Should `models/` binaries be committed or ignored? - Commit (design.md section 5 says small
  model files are in the repo); no ignore rule added.
- CLAUDE.md/skills mention Streamlit, design.md chooses FastAPI + static page - follow
  design.md for `app/README.md`.
