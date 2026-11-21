# app

FastAPI application and the static web page (HTML + JavaScript, uk/en).

- Contains no model logic: it calls the `predictor` module (`src/predictor/`) only.
- See `docs/design.md` (sections 3, 4 and 6) for the API and page layout.

## Run

```powershell
venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Or in Docker from the repository root: `docker compose up --build -d` (see the
root [README](../README.md#quick-start-the-prediction-app-in-docker)).

Open http://127.0.0.1:8000/ for the web page (uk/en) or http://127.0.0.1:8000/docs for the API. Models are loaded once at startup from `models/`
(override with the `MODELS_DIR` environment variable); startup fails if they are missing.

## Endpoints

| Method | Path | Returns |
|--------|------|---------|
| GET | `/health` | `status`, `models_loaded`, target names |
| GET | `/meta` | models, features, training ranges, per-target CV metrics, snapshot info, versions |
| POST | `/predict` | per-target `value`, `low`, `high` (± CV MAE), `explanation` (SHAP), `strict_success`, `warnings` |
| POST | `/retrain` | `source`, `snapshot`, `previous` and `new` metrics per target |
| GET | `/compare` | per-model table from the snapshot: strict success, time/RAM/GPU/CPU (median, p90), success per second |
| POST | `/recommend` | models meeting the constraints, ranked by success per second; `excluded` with failed constraints |

Example `/predict` body:

```json
{"model": "granite4.1:8b", "task_type": "b_one_tool", "prompt_length": "medium",
 "num_ctx": 2048, "concurrent_requests": 1, "cold_start": 0}
```

- `cold_start` accepts `0`/`1` or `true`/`false`. Numbers must be JSON integers.
- Invalid input returns 422 as `{"detail": [{"loc": ["body", "<field>"], "msg": ..., "type": ...}]}`.
  The same format is used for type errors (pydantic) and for values outside the training
  data (predictor: unseen model, out of range, `num_ctx` 512).
- `explanation` per target: `{"base_value": 30.42, "features": [{"feature":
  "concurrent_requests", "value": 1, "contribution": -20.23}, {"feature": "model",
  "value": "granite4.1:8b", "contribution": 13.86}, ...]}`. All 7 input features, sorted
  by absolute contribution, in the target unit; `base_value + sum(contribution) == value`.
  `null` for `cpu_mean` (range only: it would reveal the hidden value) and for models
  without native TreeSHAP (then a `no_explanation` warning is added).
- In-range values that were not measured (e.g. `num_ctx` 4096) return 200 with an
  `interpolated` warning.

## Comparison and recommendation

Both use the measured snapshot rows (same filter as training), not predictions.

- `GET /compare?task_type=a_no_tool` (`task_type` optional): one row per model, best
  strict success per second (strict success rate / median time) first.
- `POST /recommend` body, all fields optional:

  ```json
  {"max_ram_mb": 4000, "max_time_s": 60, "min_strict_success": 0.8, "task_type": null}
  ```

  RAM and time limits are checked against the 90th percentile of the runs. When nothing
  fits, the answer is 200 with `"recommended": []` and every model in `excluded` with the
  constraints it failed. Non-positive limits, `min_strict_success` outside [0, 1] or an
  unknown `task_type` return 422 in the same `detail` format.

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

## Web page

Static HTML + vanilla JS (ES modules) + Chart.js, no build step, served from `app/static/`
by the same app (`GET /` -> `index.html`, files under `/static/`).

```
app/static/
  index.html           page shell: header, nav, language switch, one <section> per page
  css/style.css        layout and colours (light and dark)
  js/app.js            entry: i18n, hash router (#calculator, #compare, ...)
  js/api.js            fetch /meta, /predict, /compare, /recommend; parses 422 errors
  js/i18n.js           uk/en dictionaries, t(key, params), language switch
  js/calculator.js     Calculator section
  js/compare.js        Compare and Recommend sections (#compare, #recommend)
  i18n/uk.json, en.json
  vendor/chart.umd.min.js   Chart.js 4.4.6 (MIT), vendored
```

- The page has no model logic: the form is built from `/meta` (training ranges) and every
  number shown comes from `/predict` unchanged.
- Warnings and errors are translated by their `code`; the API's English message is the
  fallback for unknown codes.
- Default language is Ukrainian; `?lang=en` or the header switch changes it (saved in
  `localStorage`).
- Compare shows the `/compare` table and a Chart.js bar of success per second, filtered by
  task type. Recommend sends the constraints (success entered in %, sent as a fraction)
  and shows the ranked list; an empty result shows "no model meets these constraints"
  with the failed constraint per model.
- About is static content from `docs/design.md` sections 3 and 7: an inline SVG
  architecture diagram (labels translated through `data-i18n`) and the validity limits.
  It needs no JS module.
- Adding a section (Retrain): fill its `<section>` in
  `index.html`, add a module and register its init function in `SECTIONS` in `js/app.js`,
  add keys to both `uk.json` and `en.json` (`tests/test_web.py` checks they match).

## Tests

```powershell
venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_api_retrain.py tests/test_api_compare.py tests/test_web.py
```
