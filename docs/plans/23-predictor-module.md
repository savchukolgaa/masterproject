# Plan: #23 Add predictor module with tests

Status: Implemented
Issue: #23
Branch: feature/23-predictor-module

## Goal
A `predictor` module with pure functions that load models and return predictions with
error bands, a strict-success estimate and warnings. Inputs outside the training ranges
are rejected or flagged (no extrapolation to unseen models). No web code. Depends on #22
(models + `metadata.json`), follows `docs/design.md` (#20, sections 3, 5, 7).

## Approach
Package `src/predictor/` (importable as `predictor` via `pythonpath = ["src"]` in
`pyproject.toml`), split into small modules:

- `predictor/store.py`
  - `load_store(models_dir="models", snapshot=None) -> ModelStore`: reads
    `metadata.json`, loads each `targets.<name>.file` with joblib, and computes the
    strict-success table from the snapshot named in `metadata.snapshot.file`
    (default `data_snapshots/`), using the same `excluded_num_ctx` filter as training.
  - `ModelStore`: frozen dataclass (`metadata`, `models: dict[str, Pipeline]`,
    `success: DataFrame` with `model, task_type, rate, n`). Loaded once by callers
    (the API will cache it); all other functions take it as an argument -> pure.
- `predictor/validation.py`
  - `validate(config, metadata) -> (errors, warnings)` using `features` and
    `training_ranges` from metadata:
    - unknown `model` / `task_type` / `prompt_length` -> **error** (rejected;
      unseen models are never predicted, design section 7);
    - numeric value outside `[min, max]` -> **error**;
    - numeric inside range but not a measured value (e.g. `num_ctx` 4096,
      `concurrent_requests` 3) -> **warning** "interpolated, not measured";
    - `num_ctx` in `excluded_num_ctx` (512) -> **error** (prompt truncation);
    - missing / wrong-type fields -> **error**.
  - `model_size_b` is derived from `features.model_size_b`, never taken from input.
- `predictor/predict.py`
  - `Config`: dataclass with `model, task_type, prompt_length, num_ctx,
    concurrent_requests, cold_start`.
  - `predict(store, config) -> Prediction`; raises `InvalidInput(errors)` when
    validation fails (callers turn it into HTTP 422 later).
  - `Prediction`: `targets: dict[str, TargetPrediction]`, `strict_success`,
    `warnings: list[str]`, plus `to_dict()` for JSON.
  - `TargetPrediction`: `value`, `low`, `high`, `unit`, `range_only`, `r2`, `mae`.
    - Error band: `value ± cv.mae` from metadata (simple, honest, matches the
      metrics shown in the thesis); `low` clipped at 0.
    - `cpu_mean` (`range_only: true`): `value` set to `None`, only `low`/`high`
      returned, plus a warning about R² ≈ 0.18.
    - `gpu_mem_peak_mb`: fixed warning that it is almost constant (design section 7).
  - Strict success: measured rate for (model, task_type) with `n`; warning if `n` is
    small (< 30).
  - Warnings are stable codes + English text (`{"code": "interpolated",
    "message": ...}`), so the UI can translate them to uk/en later (F7).
- `predictor/__init__.py`: re-export `load_store`, `predict`, `validate`, `Config`,
  `InvalidInput`.

Key decisions:
- Rejection (error) for categorical and out-of-range values; flag (warning) for
  in-range unmeasured numeric values.
- No numpy/pandas objects in returned dicts (plain floats) to keep JSON simple.
- No SHAP here (phase 2, item 7).

## Steps
- [x] 1. `src/predictor/store.py`: `ModelStore`, `load_store`, success-rate table.
  Check: in a REPL `load_store()` loads 4 models; success table has 9 rows
  (3 models × 3 task types).
- [x] 2. `src/predictor/validation.py`: `validate` with the rules above.
  Check: unit tests in step 5.
- [x] 3. `src/predictor/predict.py`: `Config`, `TargetPrediction`, `Prediction`,
  `InvalidInput`, `predict`. Build the one-row DataFrame with `FEATURES` order from
  metadata (`categorical + numeric`), same as `src/train_models.py:43`.
  Check: prediction for `granite4.1:8b, b_one_tool, medium, 2048, 1, 0` is close to the
  snapshot mean of that group.
- [x] 4. Re-exports in `src/predictor/__init__.py`.
- [x] 5. `tests/test_predictor.py`:
  - fixture: real `models/` + snapshot (small, committed) loaded once per module;
  - normal case: all 4 targets present, `low <= value <= high`, `cpu_mean` value is
    None with a band, strict success in [0, 1], result is JSON-serialisable;
  - prediction close to measured group mean (loose tolerance, e.g. within 2 × MAE);
  - unknown model (`llama3:70b`) -> `InvalidInput`;
  - `num_ctx` 512 and 16384, `concurrent_requests` 8 -> `InvalidInput`;
  - `num_ctx` 4096 -> prediction plus `interpolated` warning;
  - missing field / wrong type -> `InvalidInput`;
  - `validate` called directly returns errors and warnings without predicting.
- [x] 6. Short section on the predictor API in `README.md`; status in this plan.

## Verification
- `pytest` passes (existing tests + `tests/test_predictor.py`).
- `python -c "from predictor import load_store, predict, Config; ..."` with
  `PYTHONPATH=src` prints a full prediction dict.
- `src/predictor/` imports no web framework (grep for `fastapi`/`streamlit`).

## Open questions
- Error band: `± CV MAE` vs. quantile models or RMSE-based intervals. - Default:
  `± CV MAE` from metadata; better intervals can come later without API changes.
- Unmeasured in-range values (`num_ctx` 4096, concurrency 3): reject or flag? -
  Default: flag with a warning (issue allows "rejected or flagged").
- Strict-success source: compute from snapshot at load time vs. store in
  `metadata.json` during training. - Default: compute at load time (no retraining
  needed; #22 decided not to store it in metadata).
- Snapshot sha256 check on load (CRLF issue noted in plan #22). - Default: no check now.
- Strict success for `num_ctx`/concurrency-specific rates? - Default: per
  (model, task_type) only, as in design section 5.
