# Plan: #29 Add /retrain with schema validation

Status: Implemented
Issue: #29
Branch: feature/29-retrain-endpoint

## Goal
Retrain the models from the committed snapshot or from an uploaded CSV with the same
schema, and return the new metrics. Guarded: the schema is validated first, and the
previous models are kept as a backup and stay in use if anything fails.
Depends on #22 (training pipeline, merged) and #24 (FastAPI app, not merged yet).
Design: `docs/design.md` sections 6 (`POST /retrain`) and 7 (risk: retraining on bad data).

## Approach
All retrain logic lives in a new web-free module `src/retrain.py`, built on the merged
pipeline (`train_models.train`, `src/train_models.py:117`). The FastAPI route is a thin
wrapper added last, following the #24 app structure (`app/`, "no model logic in the
API", `app/README.md`).

Contract with #23 (predictor, not merged; plan on `feature/23-predictor-module`):
- `load_store(models_dir="models", snapshot=None) -> ModelStore` reads
  `metadata.json`, loads `targets.<name>.file`, and reads the snapshot named in
  `metadata.snapshot.file` (default dir `data_snapshots/`) for strict-success rates.
- `predict(store, config) -> Prediction`, `Config(model, task_type, prompt_length,
  num_ctx, concurrent_requests, cold_start)`.
- The API caches one `ModelStore`; after a retrain it must be replaced.

`src/retrain.py`:
- `validate_snapshot(df) -> list[str]` (errors, empty = ok). Rules:
  - exactly the columns of `build_snapshot.SNAPSHOT_COLUMNS` (`src/build_snapshot.py:28`)
    must be present; extra columns -> error (no long text columns reach the models dir);
  - `model` values must be keys of `MODEL_SIZE_B` (`src/train2.py:45`), otherwise
    `model_size_b` is unknown (same check as `train_models.load_snapshot`, made explicit);
  - `task_type`, `prompt_length` in the known value sets
    (`a_no_tool|b_one_tool|c_multi_tool`, `short|medium|long`);
  - `num_ctx`, `concurrent_requests`, `cold_start`, `success_strict`, `pass_number`:
    integers; `cold_start`, `success_strict` in {0, 1}; `num_ctx`, `concurrent_requests` > 0;
  - targets numeric and >= 0; `gpu_mem_peak_mb` may have NaN (as in the snapshot);
    `total_time_s`, `ollama_ram_peak_mb`, `cpu_mean` no NaN;
  - `group_key` non-empty; enough data for nested grouped CV: after the `num_ctx`
    exclusion at least `MIN_GROUPS` (default 50) distinct `group_key` and every model
    present (otherwise `GroupKFold(5)` fails or the model is untrainable).
- `read_upload(data: bytes) -> DataFrame`: size limit (`MAX_UPLOAD_MB`, default 20),
  `utf-8-sig`, parse errors -> `SchemaError`.
- `retrain(source_csv=None, models_dir="models", backup_dir=..., exclude_num_ctx=[512])
  -> RetrainResult`:
  1. read + `validate_snapshot`; errors -> raise `SchemaError(errors)`, nothing touched;
  2. uploaded data is written to `data_snapshots/uploaded_<sha12>.csv` (gitignored,
     content-hash name so a failed upload never overwrites the live snapshot),
     so `metadata.snapshot.file` points to it and `load_store` finds it;
  3. `train_models.train(csv, staging_dir, exclude)` into a fresh staging dir next to
     `models/` (`models/.staging/`, removed afterwards);
  4. smoke check: `load_store(staging_dir, snapshot=csv)` + one `predict` per model
     returns finite values; failure -> `RetrainError`, live models untouched;
  5. swap: copy current `models/*.joblib` + `metadata.json` to
     `results/backups/models_previous/` (already gitignored, `.gitignore`), then move
     staged files into `models/`; on any error restore from the backup;
  6. return previous and new metrics per target (`algorithm`, `r2`, `mae`, `rmse`,
     `n_rows`, `range_only`) + snapshot info (`file`, `rows_used`, `groups_used`).
- `restore_backup(models_dir, backup_dir)` for the error path (also usable by hand).
- Module-level `threading.Lock`: a second retrain while one runs -> `RetrainBusy`.

Key decisions:
- Validation reuses the snapshot schema of #22 instead of a second schema definition.
- One backup generation (previous models only); enough for the guard in the design.
- Retrain is synchronous (nested CV on ~2300 rows takes minutes); no job queue.
- Committed models in `models/` change in the working tree after a retrain; committing
  them stays a manual decision.

## Steps
- [x] 1. `src/retrain.py`: `SchemaError`, `validate_snapshot`, `read_upload`.
  Check: `validate_snapshot(pd.read_csv("data_snapshots/experiment_2_snapshot.csv",
  encoding="utf-8-sig"))` returns `[]`.
- [x] 2. `src/retrain.py`: `retrain`, staging, smoke check, backup/swap,
  `restore_backup`, lock, `RetrainResult.to_dict()` (plain floats, JSON-ready).
  Uses `predictor.load_store/predict` per the #23 contract; if #23 is still unmerged
  when implementing, rebase on it first (no stub of the predictor in this branch).
- [x] 3. `.gitignore`: add `data_snapshots/uploaded_*.csv` and `models/.staging/`.
- [x] 4. `tests/test_retrain.py` (reuse `synthetic_export` and `FAST_GRIDS` from
  `tests/test_train_models.py`, all paths in `tmp_path`, never the real `models/`):
  - valid synthetic CSV -> new metrics for 4 targets, files in models dir replaced,
    backup dir holds the previous `metadata.json`;
  - invalid uploads -> `SchemaError` with a clear message and models dir byte-identical:
    missing column, extra text column, unknown model, bad `task_type`, negative target,
    non-integer `num_ctx`, too few groups, not a CSV, oversized upload;
  - training failure (monkeypatched `train_models.train` raising) -> previous models
    still in place, staging dir removed;
  - smoke-check failure -> previous models in place;
  - busy lock -> `RetrainBusy`.
- [x] 5. Endpoint wiring (after #24 is merged; follow its app module, store cache
  and error mapping):
  - `POST /retrain`, multipart form, optional `file: UploadFile`; no file -> retrain
    from `data_snapshots/experiment_2_snapshot.csv`;
  - pydantic response model: `source`, `snapshot`, `previous`, `new` metrics per target;
  - errors: `SchemaError` -> 422 with the list of errors; `RetrainBusy` -> 409;
    `RetrainError` -> 500 "previous models kept";
  - on success replace the cached `ModelStore` (call `load_store` again) so
    `/predict` and `/meta` use the new models;
  - add `python-multipart` to `requirements.txt` (needed for `UploadFile`).
- [x] 6. `tests/test_api_retrain.py` with `TestClient` (models dir and backup dir
  overridden to `tmp_path`, fast grids): valid upload -> 200 + metrics and `/meta`
  shows the new snapshot; wrong schema -> 422 and `/meta` unchanged; route is listed
  in `/docs` (`/openapi.json`).
- [x] 7. Docs: short "Retraining" section in `README.md` (input schema, backup
  location, how to restore); update `app/README.md` endpoint list; plan status.

## Verification
- `pytest` passes (existing tests + `tests/test_retrain.py` + `tests/test_api_retrain.py`).
- `git status` after the test run: `models/` and `data_snapshots/` unchanged.
- Manual (optional, slow): run the app, `POST /retrain` without a file; response shows
  metrics close to the current `models/metadata.json`; `results/backups/models_previous/`
  contains the old files. Revert `models/` with `git checkout models/` afterwards.
- `src/retrain.py` imports no web framework (grep `fastapi`).

## Open questions
- Unknown model names in an upload (new hardware, new models): reject or accept with a
  user-supplied `model_size_b`? - Default: reject (design section 7: no prediction for
  unmeasured models; size map is fixed in `train2.MODEL_SIZE_B`).
- Sync vs. background retrain (it takes minutes). - Default: synchronous with a lock;
  background jobs only if the page times out.
- How many backup generations? - Default: one (`models_previous/`).
- Should retrain on the default snapshot be allowed at all (it reproduces the committed
  models)? - Default: yes, as the issue asks; useful as a reset.
- Quality gate (refuse new models if R² drops a lot vs. previous)? - Default: no gate,
  but the response shows previous and new metrics side by side.
- Rebased on `main` after #23 was merged; `retrain` takes the upload as bytes
  (`retrain(upload=None, ...)`), not a path. - Default: keep; the endpoint passes
  `await file.read()`.
- The endpoint is a sync `def` (runs in the threadpool, so the event loop stays free
  during training). `BACKUP_DIR` and `SNAPSHOT_DIR` env vars were added next to
  `MODELS_DIR` so tests never touch the real dirs. - Default: keep.
- Auth for `/retrain` (it overwrites models). - Default: none; the app runs locally.
