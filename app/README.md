# app

FastAPI application and the static web page (HTML + JavaScript, uk/en).

- Contains no model logic: it calls the `predictor` module (`src/predictor/`) only.
- See `docs/design.md` (sections 3, 4 and 6) for the API and page layout.

## Run

```powershell
venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs. Models are loaded once at startup from `models/`
(override with the `MODELS_DIR` environment variable); startup fails if they are missing.

## Endpoints

| Method | Path | Returns |
|--------|------|---------|
| GET | `/health` | `status`, `models_loaded`, target names |
| GET | `/meta` | models, features, training ranges, per-target CV metrics, snapshot info, versions |
| POST | `/predict` | per-target `value`, `low`, `high` (± CV MAE), `strict_success`, `warnings` |
| POST | `/retrain` | `source`, `snapshot`, `previous` and `new` metrics per target |

Example `/predict` body:

```json
{"model": "granite4.1:8b", "task_type": "b_one_tool", "prompt_length": "medium",
 "num_ctx": 2048, "concurrent_requests": 1, "cold_start": 0}
```

- `cold_start` accepts `0`/`1` or `true`/`false`. Numbers must be JSON integers.
- Invalid input returns 422 as `{"detail": [{"loc": ["body", "<field>"], "msg": ..., "type": ...}]}`.
  The same format is used for type errors (pydantic) and for values outside the training
  data (predictor: unseen model, out of range, `num_ctx` 512).
- In-range values that were not measured (e.g. `num_ctx` 4096) return 200 with an
  `interpolated` warning.

## Retraining

`POST /retrain` takes an optional multipart `file` (CSV with the snapshot columns).
Without a file it retrains from `data_snapshots/experiment_2_snapshot.csv`. It runs
`src/retrain.py` and takes minutes.

```powershell
curl.exe -F "file=@my_snapshot.csv" http://127.0.0.1:8000/retrain
```

- 422: the CSV does not match the schema (same `detail` format, `loc` = `["body", "file"]`).
- 409: another retrain is running. 500: training failed.
- In every error case the previous models stay in use. On success the API reloads the
  models at once. The previous models are kept in `results/backups/models_previous/`.
- `BACKUP_DIR` and `SNAPSHOT_DIR` override the backup and upload dirs (used by tests).

## Tests

```powershell
venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_api_retrain.py
```
