# Plan: #25 Add web page calculator with uk/en switch

Status: Implemented
Issue: #25
Branch: feature/25-web-calculator

## Goal
A static HTML + JS page served by FastAPI where the user enters an agent configuration
and sees predictions. Acceptance:
- the calculator calls `/predict` and shows results with error bands and validity limits;
- a uk/en switch in the header changes all labels;
- the page contains no model logic.
Depends on #24 (merged). Design: `docs/design.md` sections 4 (stack), 6 (page sections),
7 (validity limits).

## Approach
Stack (`docs/design.md:63-64`): static HTML + vanilla JS + Chart.js, i18n through
`uk.json` / `en.json`, no build step, served by the same FastAPI app (no CORS,
`docs/plans/24-fastapi-service.md`).

Files (all new except `app/main.py` and docs):
- `app/static/index.html`: one page shell.
  - Header: title, nav with all five sections from `docs/design.md:94`
    (Calculator, Comparison, Recommendation, Retraining, About), language switch `uk | en`.
  - One `<section id="calculator">` implemented now. The other four exist as
    `<section id="comparison|recommendation|retraining|about" hidden>` with a
    "coming later" placeholder, so #29 (`/retrain`) and phase 2 issues only fill in a
    section and its JS module. Hash routing (`#calculator`, `#retraining`, ...) shows
    one section at a time; default `#calculator`.
  - All visible text uses `data-i18n="key"` (and `data-i18n-placeholder` / `-title`
    where needed); no hard-coded UI strings in JS.
- `app/static/css/style.css`: small hand-written CSS (layout, cards, warning colours,
  responsive form); no framework.
- `app/static/js/api.js`: `getMeta()`, `predict(config)`; parses the 422 format
  `{"detail": [{"loc": ["body", field], "msg", "type"}]}` (same shape for pydantic and
  predictor errors, `app/main.py:38-43`) into `{field, code, msg}`.
- `app/static/js/i18n.js`: loads `/static/i18n/<lang>.json`, applies it to `[data-i18n]`,
  `t(key, params)` helper with `{name}` substitution, falls back to `en` then to the key.
  Language: `?lang=` > `localStorage` > `navigator.language` starting with `uk` > `en`.
  Sets `<html lang>`. Re-renders the current result and chart on switch (no new request).
- `app/static/js/calculator.js`: the Calculator section.
  - Builds the form from `GET /meta` (`training_ranges`), not from constants: `model`,
    `task_type`, `prompt_length` as selects of the measured values; `num_ctx` and
    `concurrent_requests` as number inputs with `min`/`max` from metadata plus a hint
    "measured: 2048, 8192"; `cold_start` as a checkbox. Option labels are translated
    via i18n keys (e.g. `task_type.b_one_tool`), raw value shown if a key is missing.
  - Validity limits shown next to the form: training ranges, measured models only
    ("predictions do not transfer to unseen model sizes", `docs/design.md:100-101`),
    excluded `num_ctx` (`snapshot.excluded_num_ctx`), snapshot rows/groups.
  - Client-side checks only mirror metadata (`min`/`max`, integer) for fast feedback;
    the server stays the source of truth and its 422 messages are shown per field.
  - Submit -> `POST /predict` -> result cards per target: `value` with unit, error band
    `low..high` (± CV MAE), model quality (`R²`, `MAE`, algorithm from `/meta`).
    `cpu_mean` (`range_only`, `value: null`) shown only as a range with a warning.
    `strict_success` as a percentage with `n`; "no data" if null.
  - Warnings list: translated by `code` (`interpolated`, `range_only`, `near_constant`,
    `no_success_data`, `few_runs`; `src/predictor/predict.py:100-118`,
    `src/predictor/validation.py:69`), English `message` as fallback for unknown codes.
  - Chart.js horizontal bar per target group (time; RAM and GPU memory in MB) with the
    error band drawn as a floating bar `[low, high]` and the point value as a marker.
    No computation beyond formatting values the API returned.
- `app/static/js/app.js`: entry point: init i18n, hash router, section modules
  (registry `{calculator: initCalculator}`; later sections register themselves the
  same way).
- `app/static/i18n/uk.json`, `app/static/i18n/en.json`: flat key -> string, same key set.
- `app/static/vendor/chart.umd.min.js`: Chart.js 4.x vendored (one file, works offline
  and in Docker without CDN). License header kept.
- `app/main.py`: minimal, additive change to reduce conflicts with #29:
  - `app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")` with
    `STATIC_DIR = Path(__file__).parent / "static"` (not CWD-relative);
  - `GET /` -> `FileResponse(STATIC_DIR / "index.html")`, `include_in_schema=False`.
  - Placed after the existing routes; import lines are the only overlap with #29
    (it also adds `from pathlib import Path`), resolve on rebase.
- `tests/test_web.py`: TestClient checks (see steps).
- `app/README.md`, `README.md`: open `http://127.0.0.1:8000/` for the page.

Key decisions:
- No model logic in the page: it never computes predictions, bands or ranges; it only
  renders `/meta` and `/predict`. Test greps for forbidden patterns.
- Error codes, not English messages, drive translation; the server message is a fallback.
- One HTML page with hidden sections instead of several HTML files: shared header,
  language switch and i18n state; adding a section = one `<section>` + one JS module +
  i18n keys.
- ES modules (`<script type="module">`), no bundler.

## Steps
- [x] 1. Static serving: `app/main.py` mounts `app/static`, `GET /` returns
  `index.html`; create a minimal `app/static/index.html`.
  Check: `uvicorn app.main:app`, `/` returns 200 HTML, `/static/...` serves files,
  `/docs` unchanged (no `/` in schema); existing `pytest tests/test_api.py` passes.
- [x] 2. Page shell: header (title, nav with 5 sections, `uk | en`), hash router in
  `app.js`, four placeholder sections, `style.css`.
  Check: clicking nav switches sections; `#retraining` deep link opens that section.
- [x] 3. i18n: `i18n.js`, `uk.json`, `en.json` with keys for the shell; language
  detection and persistence.
  Check: switch changes every label in header and placeholders; reload keeps language.
- [x] 4. Calculator form from `/meta` (`api.js`, `calculator.js`), validity-limits panel.
  Check: options match `models/metadata.json`; `num_ctx` min/max 2048/8192;
  limits panel shows measured models and excluded `num_ctx` 512.
- [x] 5. Predict and results: cards with value, band, unit, R²/MAE; cpu range-only;
  strict success; translated warnings; 422 errors shown at the fields.
  Check: example config (`granite4.1:8b`, `b_one_tool`, `medium`, 2048, 1, 0) shows
  4 targets; `num_ctx` 4096 shows the `interpolated` warning; `num_ctx` 512 typed
  manually (bypassing `min`) shows the server error at the field.
- [x] 6. Chart.js: vendor `chart.umd.min.js`; band chart in the results; re-render on
  language switch.
  Check: bars match `low/high/value` of the response; labels change with language.
- [x] 7. Complete translations: every `data-i18n` key and every option/warning code
  present in both `uk.json` and `en.json`.
  Check: test from step 8 passes; manual pass in both languages with no raw keys.
- [x] 8. `tests/test_web.py`:
  - `GET /` -> 200, `text/html`, contains the five section ids and the language switch;
  - `/static/i18n/uk.json` and `en.json` load, are valid JSON, have identical key sets;
  - every `data-i18n` key in `index.html` exists in both dictionaries;
  - i18n contains keys for all warning codes the predictor emits and all
    `task_type` / `prompt_length` values in `models/metadata.json`;
  - no model logic: `app/static/js/*.js` (excluding `vendor/`) do not contain
    `joblib|sklearn|xgboost|predict_proba` and do not hard-code training ranges
    (e.g. no `8192`, `2048` literals).
  Check: `pytest` passes.
- [x] 9. Docs: `app/README.md` (page URL, file layout, how to add a section),
  `README.md` run line; set Status in this plan.

## Verification
- `ruff check .` (if configured) and `pytest` pass, including `tests/test_web.py`.
- Manual: `venv\Scripts\python.exe -m uvicorn app.main:app --reload`, open
  `http://127.0.0.1:8000/`:
  - calculator predicts for the example config; bands and quality metrics shown;
  - `cpu_mean` shown only as a range with a warning;
  - `num_ctx` 4096 -> interpolation warning; 512 -> field error from the server;
  - uk/en switch changes all labels, results and chart without a new request;
  - browser console has no errors; layout usable at narrow width.
- No data collection scripts are run.

## Open questions
- Chart.js from CDN or vendored? - Default: vendored file in `app/static/vendor/`
  (offline, Docker-friendly, no build step).
- Default language? - Default: browser language (`uk*` -> uk), otherwise en; saved
  in `localStorage`.
- Should `strict_success` also get a chart? - Default: no, a percentage with `n` is enough.
- Rebase order with #29 (both touch `app/main.py` imports and `README.md`)? - Default:
  whichever merges second rebases; the Retraining section UI belongs to #29 or a
  follow-up issue, this plan only reserves the placeholder section.
- Label `app` says "Streamlit app" but design chose static HTML + JS. - Default: keep
  the label, ignore the outdated description.

## Changes during implementation
The user supplied a design mockup (Calculator, Compare, Recommend screens). The page
follows its layout (header with logo, nav and UK/EN switch; form card left; four KPI
cards, strict-success bar and warnings card right; hardware footer) and its colours.
Deviations from the plan above and from the mockup:
- Section ids follow the mockup nav: `calculator`, `compare`, `recommend`, `retrain`,
  `about` (plan had `comparison`, `recommendation`, `retraining`).
- Default language is Ukrainian (CLAUDE.md: app UI in Ukrainian), not the browser
  language; `?lang=` and `localStorage` still override it.
- `num_ctx` and `concurrent_requests` are selects (as in the mockup), not number inputs:
  measured values plus in-range unmeasured ones (num_ctx powers of two, concurrency
  integers) marked "(warning)"; all built from `/meta`, excluded `num_ctx` never offered.
  A 512 request is still rejected by the server and shown at the field (checked by
  injecting the option in the browser).
- Warning codes are the real API codes (`interpolated`, `range_only`, `near_constant`,
  `no_success_data`, `few_runs`), not the mockup's illustrative `CPU_RANGE_ONLY`,
  `GPU_CONSTANT`, `CTX_4096`; renaming them would change the #23/#24 API contract.
- The mockup's SHAP card is left out: `/predict` has no SHAP yet (phase 2,
  `docs/design.md` section 8, item 7). The chart card in its place shows the error
  bands (Chart.js floating bar per target, value as a dot).
- Compare and Recommend screens are placeholders: there are no `/compare` and
  `/recommend` endpoints yet (phase 2, item 6), and computing them in the page would
  break "no model logic". Their headings match the mockup.
- KPI cards show `± MAE` (the band from the API) plus R² and MAE, so model quality is
  next to every result (`docs/design.md` F5).
- The worktree has no `venv/`; checks used the main checkout's venv. ruff is not
  installed (not in `requirements.txt`), so it was skipped.

