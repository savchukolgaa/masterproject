# Plan: #26 Add /compare and /recommend endpoints and pages

Status: Implemented
Issue: #26
Branch: feature/26-compare-recommend

## Goal
Let users compare the measured models and get recommendations for hardware constraints
(`docs/design.md:19-20`, `docs/design.md:89-90`).
- `GET /compare` returns a per-model table built from the snapshot.
- `POST /recommend` filters models by max RAM, max time and min strict success, and ranks
  the rest by strict success per second.
- Comparison and Recommendation sections on the web page, uk/en.
- An empty result for impossible constraints is shown clearly.

Depends on #24 (merged) and #25 (web page shell, planned in parallel, not merged).

## Approach
Backend first, page last. The API holds no model logic (`docs/design.md:56`), so all
aggregation lives in the predictor package and the routes only reshape the result.

Data: the training snapshot (`data_snapshots/experiment_2_snapshot.csv`) with the same row
filter as training (`num_ctx` in `metadata["snapshot"]["excluded_num_ctx"]` dropped, see
`src/predictor/store.py:23-28`). 2268 rows, 756 per model, columns `model`, `task_type`,
`total_time_s`, `ollama_ram_peak_mb`, `gpu_mem_peak_mb`, `cpu_mean`, `success_strict`.
These are measured values, not predictions; the response says so (`source: "snapshot"`).

Files:
- `src/predictor/store.py`: add one field `runs: pd.DataFrame | None = None` to
  `ModelStore` (filtered snapshot rows, kept columns only). `load_store` already reads the
  snapshot; it fills `runs` from the same frame. Default `None` keeps existing callers and
  tests working. This is the only change to existing predictor code.
- `src/predictor/compare.py` (new, pure functions, no web code):
  - `compare(store, task_type=None) -> list[dict]`: one row per model: `model`,
    `model_size_b` (from metadata), `n`, `strict_success` (rate), `time_s` (median, p90),
    `ram_mb` (median, p90), `gpu_mem_mb` (median), `cpu_mean` (median),
    `success_per_s` = `strict_success / time_s.median`. Optional `task_type` filter,
    validated against `training_ranges["task_type"]["values"]` (raises `InvalidInput`
    with code `unknown_value`, same format as `/predict`).
  - `recommend(store, max_ram_mb=None, max_time_s=None, min_strict_success=None,
    task_type=None) -> dict`: builds on `compare`; a model passes when
    `ram_mb.p90 <= max_ram_mb`, `time_s.p90 <= max_time_s`,
    `strict_success >= min_strict_success` (conservative p90, see open questions).
    Returns `{"recommended": [...ranked by success_per_s desc...],
    "excluded": [{"model", "failed": ["max_ram_mb", ...]}], "constraints": {...}}`.
    Invalid constraints (negative, `min_strict_success` outside [0, 1]) raise
    `InvalidInput` with stable codes (`out_of_range`). All constraints optional: none
    given -> every model ranked.
  - Export `compare`, `recommend` from `src/predictor/__init__.py`.
- `app/compare_routes.py` (new): an `APIRouter` with `GET /compare?task_type=` and
  `POST /recommend`, plus their pydantic schemas (`CompareRow`, `CompareResponse`,
  `RecommendRequest` with `extra="forbid"` and an example, `RecommendResponse`). Kept
  in its own module so `app/main.py` and `app/schemas.py` (also touched by #29
  `/retrain`) change by two lines only. Store comes from `request.app.state.store`
  (same as `app/main.py:38-39`, no import from `main` to avoid a cycle).
  `InvalidInput` already maps to 422 via the handler in `app/main.py:42-47`.
- `app/main.py`: `from app.compare_routes import router as compare_router` and
  `app.include_router(compare_router)`. Nothing else.
- Web page (last step, after #25 is merged): Comparison and Recommendation sections in
  the #25 page, i18n keys in its `uk.json` / `en.json`, JS calls `/compare` and
  `/recommend` only (no logic in the page).

Key decisions:
- Per-model granularity (3 models) with an optional `task_type` filter; per-configuration
  ranking is out of scope.
- Empty recommendation is a normal 200 with `recommended: []` and `excluded` listing the
  failed constraint(s) per model, so the page can explain why nothing fits.
- Ranking metric: strict success rate / median `total_time_s` (higher is better).

## Steps
- [x] 1. `src/predictor/store.py`: add `runs` field to `ModelStore`, fill it in
  `load_store`. Check: `pytest tests/test_predictor.py tests/test_api.py` still green.
- [x] 2. `src/predictor/compare.py`: `compare()` with the per-model aggregates and the
  `task_type` filter. Check: new `tests/test_compare.py` - 3 rows, `n` = 756 each,
  rates match `store.success` aggregated per model, `p90 >= median`, unknown
  `task_type` raises `InvalidInput`.
- [x] 3. `recommend()` in the same module. Tests: no constraints -> all 3 ranked by
  `success_per_s` desc; `max_ram_mb=2000` keeps only `lfm3:1.7b-q4_K_M`
  (median RAM about 1.4 GB, others 2.7 GB and 6.3 GB; assert via computed p90, not
  hard-coded numbers); impossible constraints (`max_ram_mb=1`) -> empty `recommended`,
  every model in `excluded` with `max_ram_mb` in `failed`; `min_strict_success=1.5`
  and negative limits raise `InvalidInput`.
- [x] 4. `app/compare_routes.py` + two lines in `app/main.py`. Check:
  new `tests/test_api_compare.py` with `TestClient`: `GET /compare` 200 and 3 rows,
  `?task_type=a_no_tool` works, unknown `task_type` -> 422 in the `{"detail": [...]}`
  format; `POST /recommend` valid, empty result (200, `recommended == []`), extra field
  -> 422, bad range -> 422. Both endpoints appear in `/openapi.json`.
- [x] 5. Docs: `app/README.md` endpoint table and example bodies; mark step 6 in
  `docs/design.md:116` only if the design doc tracks status (otherwise leave it).
- [x] 6. Web page (after #25 merge; rebased onto `main`): add Comparison
  (table, optional task filter, Chart.js bar of success per second) and Recommendation
  (form: max RAM, max time, min strict success, task type; ranked list) sections to the
  #25 page, following its section/i18n/fetch helpers. Empty result shows a translated
  "No model meets these constraints" message plus the failed constraints per model.
  Add all labels to `uk.json` and `en.json`. Check manually: `uvicorn app.main:app`,
  switch uk/en, try `max_ram_mb=1`.

## Verification
- `ruff check src app tests` (if configured in `pyproject.toml`).
- `venv\Scripts\python.exe -m pytest` - all tests green, including the new
  `tests/test_compare.py` and `tests/test_api_compare.py`.
- `uvicorn app.main:app --reload`, open `/docs`: try `/compare` and `/recommend`;
  after step 6, the page sections in both languages.

## Open questions
- Which statistic do constraints use? - Default: p90 for RAM and time (conservative,
  "fits in most runs"); median shown in the table too.
- Rank by success per second over all task types or per chosen task type? - Default:
  all rows, narrowed when `task_type` is given.
- Should `/recommend` also accept GPU memory limit? - Default: no (GPU memory is almost
  constant, `docs/design.md:76`); can be added later.
- If #29 changes `ModelStore` or `load_store` (reload after retrain) - resolved: #29 is
  merged and reloads via `load_store(..., snapshot=...)`, so `runs` refreshes after retrain.
- Implementation notes: the 422 for an unknown `task_type` in `GET /compare` reuses the
  shared `InvalidInput` handler, so `loc` is `["body", "task_type"]` although it is a
  query parameter - acceptable (the page reads `type`/`msg`); change the handler later if
  needed. `/recommend` numbers are strict JSON numbers (strings rejected), like `/predict`.
- Page (step 6): one module `app/static/js/compare.js` for both sections (keeps
  `calculator.js` untouched); its small `el`/number helpers duplicate the calculator's
  instead of refactoring #25 code. The success limit is entered in percent and sent as a
  fraction (unit conversion only).
