# Plan: #24 Add FastAPI service: /health, /meta, /predict

Status: Implemented
Issue: #24
Branch: feature/24-fastapi-service

## Goal
Expose the predictor through FastAPI with typed request and response schemas.
`GET /health`, `GET /meta`, `POST /predict` work and appear in `/docs`; invalid input
returns 422 with a clear message; TestClient tests cover all three endpoints.
Depends on #23 (predictor module); follows `docs/design.md` sections 3, 4, 6, 7.

## Approach
The predictor contract is taken from `docs/plans/23-predictor-module.md` (branch
`feature/23-predictor-module`, not merged yet):
`load_store(models_dir="models", snapshot=None) -> ModelStore`,
`predict(store, config) -> Prediction` (raises `InvalidInput(errors)`),
`validate(config, metadata) -> (errors, warnings)`, `Config` dataclass,
`Prediction.to_dict()`, warnings as `{"code", "message"}`.
This branch is based on `main`, so it is implemented after #23 is merged (rebase onto
`main` first). The API contains no model logic (`docs/design.md:56`).

Files:
- `app/__init__.py`: makes `app` a package (`uvicorn app.main:app`).
- `app/main.py`: `FastAPI` instance, lifespan, routes.
  - Lifespan: `load_store(models_dir)` once, kept in `app.state.store`; models dir from
    env `MODELS_DIR` (default `models`, resolved against the repo root, not CWD).
    Startup fails loudly if models cannot be loaded (no half-working service).
  - Dependency `get_store(request)` returns the cached store (tests can override it).
  - `GET /health` -> `{"status": "ok", "models_loaded": true, "targets": [...]}`.
  - `GET /meta` -> models, `features`, `training_ranges`, per-target metrics
    (`algorithm`, `r2`, `mae`, `rmse`, `unit`, `range_only`), `snapshot`
    (`file`, `rows_used`, `groups_used`, `excluded_num_ctx`), `versions`.
    Built from `store.metadata` only (reshaping, no computation).
  - `POST /predict` -> `PredictResponse` from `Prediction.to_dict()`.
  - Exception handler: `InvalidInput` -> HTTP 422 with the same shape as FastAPI's
    own validation errors: `{"detail": [{"loc": ["body", field], "msg": ..., "type": ...}]}`,
    so the web page handles one error format.
- `app/schemas.py`: pydantic v2 models.
  - `PredictRequest`: `model: str`, `task_type: str`, `prompt_length: str`,
    `num_ctx: StrictInt`, `concurrent_requests: StrictInt`, `cold_start: StrictBool | 0/1`
    (see open questions); `model_config = ConfigDict(extra="forbid")`; an example in
    `json_schema_extra` for `/docs` (`granite4.1:8b, b_one_tool, medium, 2048, 1, 0`).
    Pydantic checks types and presence only; allowed values and ranges come from
    `metadata.json` via `predictor.validate` (single source of truth, no duplicated
    ranges in the API). `model_size_b` is not accepted (derived by the predictor).
  - `TargetOut` (`value: float | None`, `low`, `high`, `unit`, `range_only`, `r2`,
    `mae`), `StrictSuccessOut` (`rate`, `n`), `WarningOut` (`code`, `message`),
    `PredictResponse` (`targets: dict[str, TargetOut]`, `strict_success`,
    `warnings: list[WarningOut]`), `MetaResponse`, `HealthResponse`.
- `requirements.txt`: add `fastapi`, `uvicorn[standard]`, `httpx` (TestClient).
- `pyproject.toml`: `pythonpath = ["src", "."]` so tests import both `predictor` and `app`.
- `tests/test_api.py`: TestClient tests (real `models/`, client created once per module
  with `with TestClient(app)` so the lifespan runs).
- `app/README.md`, `README.md`: how to run (`uvicorn app.main:app --reload`, `/docs`).

Key decisions:
- Two validation layers, one error format: pydantic (types, missing/extra fields) and
  the predictor (values and ranges from metadata); both answer 422.
- Warnings (interpolated values, cpu range only, gpu almost constant, small `n`) are
  returned in the 200 response, not as errors.
- No CORS: the web page (#25) is served by the same app.
- No SHAP, `/compare`, `/recommend`, `/retrain` (later phases).

## Steps
- [x] 1. Rebase on `main` after #23 is merged; confirm the real predictor signatures
  match the contract above (adjust this plan if not).
  Check: `python -c "from predictor import load_store, predict, validate, Config, InvalidInput"`
  with `PYTHONPATH=src`.
- [x] 2. Dependencies: `fastapi`, `uvicorn[standard]`, `httpx` in `requirements.txt`;
  `pythonpath = ["src", "."]` in `pyproject.toml`.
  Check: `pip install -r requirements.txt`; existing `pytest` still passes.
- [x] 3. `app/schemas.py` with the request and response models above.
  Check: `PredictRequest.model_json_schema()` lists the 6 fields and the example.
- [x] 4. `app/main.py`: lifespan, `get_store`, `/health`, `/meta`, `/predict`,
  `InvalidInput` handler; `app/__init__.py`.
  Check: `uvicorn app.main:app` starts; `/docs` shows the three endpoints with schemas;
  the example request returns 200.
- [x] 5. `tests/test_api.py`:
  - `/health` -> 200, `status == "ok"`, 4 targets;
  - `/meta` -> 200, 3 models, `training_ranges.num_ctx` = 2048..8192,
    `cpu_mean.range_only` true, versions present;
  - `/predict` valid -> 200, 4 targets, `low <= value <= high` where value is set,
    `cpu_mean.value` is null, `strict_success.rate` in [0, 1];
  - `/predict` with `num_ctx` 4096 -> 200 and a warning with code `interpolated`;
  - 422 cases: unknown model `llama3:70b`, `num_ctx` 512 and 16384,
    `concurrent_requests` 8, missing field, wrong type (`num_ctx: "big"`),
    extra field (`model_size_b`); each `detail[*].loc` names the bad field;
  - `/openapi.json` contains `/health`, `/meta`, `/predict`.
  Check: `pytest tests/test_api.py`.
- [x] 6. Docs: run instructions in `app/README.md` and `README.md`; set Status in this plan.

## Verification
- `pytest` passes (all tests, including `tests/test_api.py`).
- Manual: `uvicorn app.main:app`, open `http://127.0.0.1:8000/docs`, try `/predict` with the
  example and with `num_ctx: 512` (422 with a readable message).
- `grep -r "joblib\|sklearn\|xgboost" app/` finds nothing (no model logic in the API).

## Open questions
- `cold_start` type: bool or int 0/1? - Default: accept both (`StrictBool` or 0/1),
  pass an int to the predictor, matching `metadata.json` (`cold_start` 0..1).
- Strict types (`"2048"` as a string rejected)? - Default: yes, `StrictInt`, clearer
  errors for the web page.
- Should `/health` return 503 instead of crashing at startup when models are missing? -
  Default: fail at startup (simple; Docker restart shows the problem).
- `/meta` include per-candidate metrics (LinearRegression, RandomForest)? - Default:
  no, only the selected algorithm; candidates stay in `metadata.json` and the thesis.
- Should a `describe(store)` helper for `/meta` live in the predictor instead of the API?
  - Default: keep the reshaping in `app/main.py`; move it if #23 adds such a helper.
- Added during implementation: `app/__init__.py` puts `src/` on `sys.path`, because
  `predictor` lives in `src/` and `uvicorn app.main:app` from the repo root could not
  import it. Alternative: set `PYTHONPATH=src` (e.g. in the Dockerfile) and drop the shim.
- Starlette warns that `httpx` with its TestClient is deprecated in favour of `httpx2`. -
  Default: keep `httpx` (tests pass); switch when the warning becomes an error.
