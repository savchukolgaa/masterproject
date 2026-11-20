# Plan: #27 Add SHAP explanations to /predict and the page

Status: In progress (steps 1-5 done; step 6 waits for #25)
Issue: #27
Branch: feature/27-shap-explanations

## Goal
Explain each prediction with the top contributing features.
- `/predict` returns top SHAP features per target.
- The calculator page shows them as a chart.
- Tests check that contributions plus base value equal the prediction.

Depends on #23 (predictor, merged), #24 (API, merged), #25 (web page, in progress).
Design: `docs/design.md:18` (F2), `docs/design.md:66` (native TreeSHAP),
`docs/design.md:88` (`/predict` returns SHAP top features).

## Approach
Backend first (predictor + schema), web page last (plugs into #25 when it is merged).

Facts from the code:
- All four targets are XGBoost pipelines (`models/metadata.json`), steps
  `prep` (ColumnTransformer: `cat` one-hot, `num` passthrough) + `model`
  (`src/train.py:101-115`). xgboost 3.2.0; the `shap` library cannot read it, so use
  `booster.predict(DMatrix(Xt), pred_contribs=True)`; the last column is the bias
  (base value) - same as `src/shap_exp2.py:51-58`.
- Transformed columns: `cat__model_<v>`, `cat__task_type_<v>`, `cat__prompt_length_<v>`,
  `num__model_size_b`, `num__num_ctx`, `num__concurrent_requests`, `num__cold_start`.
- `/predict` builds the response with `PredictResponse(**predict(...).to_dict())`
  (`app/main.py:71-75`), so new dataclass fields reach the API with a schema change only.

New module `src/predictor/explain.py` (pure, no web code):
- `explain_target(pipe, X, metadata) -> Explanation | None`:
  - `Xt = pipe[:-1].transform(X)`; `contribs = pipe[-1].get_booster().predict(
    xgb.DMatrix(Xt), pred_contribs=True)[0]`; `base = contribs[-1]`.
  - Aggregate one-hot columns into the 7 original features by summing. Map columns by the
    transformer prefix (`cat__` -> longest matching categorical name, `num__` -> numeric
    name as is). Do not reuse `original_feature` from `src/shap_exp2.py:61`: it would
    merge `model_size_b` into `model` because `"model_size_b".startswith("model_")`.
  - Returns `Explanation(base_value, features=[FeatureContribution(feature, value,
    contribution)])`, all 7 original features sorted by `|contribution|` descending.
    `value` is the input value shown next to the bar (e.g. `num_ctx=4096`).
  - Non-XGBoost pipelines (possible after `/retrain`, #29) -> `None` (no explanation,
    no crash); `predict` then adds warning `no_explanation` for that target.
- Note on sums: one-hot columns of the other categories also carry contributions
  ("not granite4.1:3b"); summing them into the original feature keeps additivity exact.

Changes to existing files (kept small; #29 also edits `app/`):
- `src/predictor/predict.py`: `TargetPrediction` gets `explanation: Explanation | None =
  None` (last field, default, so existing constructors keep working); `predict` calls
  `explain_target` per target. Range-only targets (`cpu_mean`, value hidden) get
  `explanation=None`, because base + contributions would reveal the hidden value.
- `src/predictor/__init__.py`: export `Explanation`, `FeatureContribution`, `explain_target`.
- `app/schemas.py`: add `FeatureContributionOut(feature: str, value: str | int,
  contribution: float)`, `ExplanationOut(base_value: float, features:
  list[FeatureContributionOut])`; `TargetOut.explanation: ExplanationOut | None = None`.
- `app/main.py`: no change.
- Contributions are in the target unit (s, MB), same as `value`.

## Steps
- [x] 1. `src/predictor/explain.py`: dataclasses `FeatureContribution`, `Explanation`,
  function `explain_target` and the column-to-feature mapping helper.
  Check: quick call on `models/total_time_s.joblib` with `EXAMPLE_REQUEST`; 7 features.
- [x] 2. `tests/test_explain.py` (predictor level, real `models/`):
  - additivity: for each XGBoost target and several configs (each model, each task type,
    an interpolated `num_ctx`), `base_value + sum(contributions) == pipe.predict(X)`
    with `pytest.approx(rel=1e-4, abs=1e-3)` (float32 inside xgboost);
  - exactly the 7 original features from `metadata["features"]`, no `cat__`/`num__`
    names, `model_size_b` separate from `model`;
  - sorted by absolute contribution;
  - a non-XGBoost pipeline (small `LinearRegression` pipeline fitted in the test)
    returns `None`.
- [x] 3. `src/predictor/predict.py` + `__init__.py`: add `explanation` to
  `TargetPrediction`, call `explain_target`, `None` for range-only targets, warning
  `no_explanation` when `None` for a non-range-only target.
  Extend `tests/test_predictor.py`: explanations present for time/RAM/GPU, `None` for
  `cpu_mean`, additivity against `TargetPrediction.value`.
- [x] 4. `app/schemas.py`: `FeatureContributionOut`, `ExplanationOut`,
  `TargetOut.explanation`. Extend `tests/test_api.py`: `/predict` returns `explanation`
  per target, base + contributions == `value` (approx), `cpu_mean.explanation is None`;
  `/docs` schema shows the new fields.
- [x] 5. Docs: `app/README.md` (response example with `explanation`), short note in
  `src/predictor` docstring on native TreeSHAP and range-only targets.
- [ ] 6. Web page (after #25 is merged; rebase onto `main` first). In the #25 calculator
  result section:
  - one horizontal bar chart (Chart.js, already loaded by #25) per explained target:
    features on the y-axis as `label = value`, bars = contribution, positive and negative
    in two colours, base value and prediction shown in the caption;
  - no chart for `cpu_mean` (range only) and when `explanation` is `null`;
  - i18n keys in `uk.json` / `en.json`: section title, caption ("base value", "prediction"),
    the 7 feature names, tooltip text; no model logic in JS (only reads the response).
  Exact file names follow the #25 structure (expected `app/static/` with `index.html`,
  JS module and `i18n/*.json`).
  Check: open the page, predict `EXAMPLE_REQUEST`, switch uk/en, bars sum to the value.

## Verification
- `pytest` (all tests, incl. new `tests/test_explain.py`).
- `ruff check src app tests` if ruff is installed.
- `uvicorn app.main:app --reload`, `POST /predict` in `/docs`: each target except
  `cpu_mean` has `explanation` with 7 features; base + sum equals `value`.
- After step 6: the calculator page shows the charts in both languages.

## Open questions
- Return all 7 features or only top-k? - Default: all 7, sorted (only 7 exist, keeps
  additivity exact); the page may show the top 5 and fold the rest into "other".
- Explanation for range-only `cpu_mean`? - Default: none (it would reveal the hidden value).
- Explain non-XGBoost models after `/retrain`? - Default: no, `explanation=null` + warning
  `no_explanation`; exact linear contributions can be a follow-up.
- Step 6 before #25 is merged? - Default: no; backend steps 1-5 can be merged alone.
