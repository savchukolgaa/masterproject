# Plan: #22 Build training pipeline: snapshot to models and metadata

Status: Implemented
Issue: #22
Branch: feature/22-training-pipeline

## Goal
A reusable script that reads an aggregated snapshot CSV and writes trained models plus
metadata JSON to `models/`. Depends on #21 (repository layout: `models/`, `tests/`,
`data_snapshots/`, pytest) and follows `docs/design.md` (#20).

## Approach
Two small scripts, reusing the study code so the metrics stay identical:

- `src/build_snapshot.py`: reads `results/exports/experiment_2_analysis.csv` (output of
  `src/export.py`, already `valid = 1` and without `task_text`, `final_answer`,
  `tool_call_args`, see `src/export.py:27`) and writes
  `data_snapshots/experiment_2_snapshot.csv` with an explicit column whitelist only:
  - features: `model`, `task_type`, `prompt_length`, `num_ctx`, `concurrent_requests`,
    `cold_start`;
  - targets: `total_time_s`, `cpu_mean`, `ollama_ram_peak_mb`, `gpu_mem_peak_mb`;
  - extra: `group_key` (needed for grouped CV), `success_strict` (for the later
    strict-success estimate), `pass_number` (B+ diagnostics only).
  All num_ctx values are kept in the snapshot (filtering happens in training), so the
  study numbers stay reproducible from the snapshot alone. No ids, timestamps or text.
- `src/train_models.py`: reads the snapshot and writes to `models/`:
  - `<target>.joblib` for `total_time_s`, `ollama_ram_peak_mb`, `gpu_mem_peak_mb`,
    `cpu_mean` (sklearn `Pipeline` from `make_models`, `src/train.py:101`);
  - `metadata.json` (see below).
  Procedure per target: run the existing nested grouped CV (`grouped_cv`,
  `src/train2.py:69`) for LinearRegression / RandomForest / XGBoost in scenario B,
  pick the algorithm with the highest mean R², then refit it on all rows with the most
  common best params. Rows with a missing target are dropped per target (as in
  `src/train2.py:120`). `model_size_b` comes from `MODEL_SIZE_B` (`src/train2.py:47`).
  CLI: `--snapshot`, `--out` (default `models/`), `--exclude-num-ctx` (default `512`,
  pass an empty value to keep all rows, used to reproduce the study).
- `metadata.json` contents:
  - `snapshot`: file name, sha256, rows used, excluded num_ctx values;
  - `features`: categorical and numeric lists, `model_size_b` mapping;
  - `training_ranges`: categorical levels and numeric min/max of the rows used;
  - `targets.<name>`: algorithm, params, CV mean/std of R², MAE, RMSE, n_rows,
    `range_only: true` for `cpu_mean` (design: shown only as a range);
  - `versions`: python, scikit-learn, xgboost, pandas, numpy, joblib; `seed`.
- Imports from `train.py`/`train2.py` keep one source of truth for models and CV.
  `train.py` sets a matplotlib backend at import; acceptable, no figures are written.

## Steps
- [x] 1. Confirm #21 is merged into this branch (`models/`, `data_snapshots/`, `tests/`
  exist and `pytest` passes); if not, rebase on `origin/main` after #21 lands.
  Result: #21 was still open. This branch creates only the files it needs inside
  `models/`, `data_snapshots/` and `tests/` (no READMEs or `__init__.py`, which belong
  to #21); rebase on `origin/main` after #21 lands.
  Update: #21 landed during implementation; the branch was rebased on `origin/main`
  and tests use the `pythonpath` from `pyproject.toml`.
- [x] 2. Add `src/build_snapshot.py` (whitelist columns, `valid == 1`, UTF-8 with BOM,
  `--input`/`--output` args). Check: run it, the CSV has only the whitelisted columns
  and 3402 rows; `grep -c` for `task_text`/`final_answer` gives nothing.
- [x] 3. Commit `data_snapshots/experiment_2_snapshot.csv` (small, aggregated, no texts).
  Make sure `.gitignore` (`results/*.csv`, `data/`) does not hide it.
- [x] 4. Add `src/train_models.py` with `load_snapshot`, `select_and_fit(target)`,
  `build_metadata`, `main`. Reuse `make_models`, `grouped_cv`, `metrics`, `SEED`, `GRIDS`.
  Write `models/*.joblib` and `models/metadata.json`.
- [x] 5. Reproduction check: `python src/train_models.py --exclude-num-ctx "" --out
  <scratch dir>` and compare CV metrics with `results/exports/model_metrics_exp2.csv`
  (scenario B): total_time_s RandomForest R² 0.80, ollama_ram_peak_mb XGBoost R² 0.99,
  gpu_mem_peak_mb XGBoost R² 0.98, cpu_mean XGBoost R² 0.18 (thesis/ml_results_uk.md).
  Must match to rounding.
  Result: all 12 target × algorithm pairs match `model_metrics_exp2.csv` to 4 decimals
  (e.g. total_time_s RandomForest R² 0.7956, MAE 8.5516); same best algorithms.
- [x] 6. Default run (num_ctx 512 excluded) into `models/`; commit the joblib files and
  `metadata.json` (check sizes; RandomForest with 300 trees may be large, see open
  questions).
  Result: 2268 rows; XGBoost best for all 4 targets (time R² 0.88); files ~42 KB each
  with `compress=3`.
- [x] 7. Add `tests/test_train_models.py`: tiny synthetic snapshot (3 models, few
  groups) -> run training into `tmp_path`; assert files exist, metadata has all keys,
  ranges/feature list are correct, num_ctx 512 rows are excluded, a loaded model
  predicts on one row. Add `tests/test_build_snapshot.py`: text columns are dropped.
  Result: the snapshot tests live in the same file; tests use one small grid combination
  to stay fast (~40 s). The tests also caught a bug: metadata kept a reference to the
  live `GRIDS` dict; it now stores a copy.
- [x] 8. Add `joblib` and `pytest` to `requirements.txt` if missing; document both
  scripts in `README.md` (one short section) and add the new metrics (without 512) to
  `docs/lab_notebook.md` in English.

## Verification
- `pytest` passes.
- Step 5 metrics equal the study values in `model_metrics_exp2.csv`.
- `models/metadata.json` opens and lists 4 targets, features, ranges and versions.
- `python -c "import joblib; m=joblib.load('models/total_time_s.joblib'); print(m)"` works.
- The snapshot has no long text columns.

## Open questions
- Study metrics include num_ctx 512 rows, while the issue/design exclude them. -
  Default: reproduce the study with `--exclude-num-ctx ""` as a check (step 5); ship
  models trained without 512 and store their own CV metrics in metadata; note the
  difference in the lab notebook.
- Model file size (RandomForest, 300 trees, ~2000 rows) may be several MB. - Default:
  commit if under ~20 MB total; otherwise save with `joblib.dump(..., compress=3)`.
- Store per-model/task strict-success rates in metadata now? - Default: no; the snapshot
  keeps `success_strict`, the predictor issue computes them.
- Script location: `src/` next to `train2.py` vs `src/predictor/`. - Default: `src/`,
  because training is a separate layer from the predictor (design section 3).
- Decisions taken during implementation (defaults): models trained without num_ctx 512
  are shipped; `compress=3` is always used (files ~42 KB); strict-success rates are not
  in metadata; scripts live in `src/`.
- `metadata.json` stores the snapshot sha256 of the working-tree file. With
  `core.autocrlf` the CSV is CRLF on Windows checkouts and LF elsewhere, so the hash can
  differ on Linux. - Default: leave as is; if the predictor checks the hash, add
  `data_snapshots/*.csv -text` to `.gitattributes` (follow-up, possibly with #21).
