# Design: SLM Agent Resource Prediction System

## 1. Goal and users

A system that predicts the hardware resources (CPU, RAM, GPU memory) and response time
needed by a local small-language-model (SLM) agent, and helps choose a model for given
hardware limits.

Users:
- an engineer or company planning to run a local agent on its own hardware;
- the thesis author (reproducing and extending measurements).

## 2. Requirements

Functional:
- F1. Predict time, Ollama RAM peak, GPU memory peak and strict-success estimate for a
  chosen configuration (model, task type, prompt length, num_ctx, concurrency, cold start).
- F2. Explain each prediction with SHAP (top contributing features).
- F3. Compare models by quality, time, RAM and efficiency.
- F4. Recommend models for constraints (max RAM, max time, min strict success).
- F5. Show model quality and validity limits next to every result.
- F6. Retrain the prediction models from a measurement dataset (new data, new hardware).
- F7. UI in Ukrainian and English.

Non-functional:
- runs locally, no external services; reproducible with Docker;
- no raw database or long texts in the repository, only aggregated snapshots;
- predictions always labelled with error band and validity range.

Out of scope: running new Ollama measurements from the web UI, user accounts,
cloud deployment, prediction for models outside the training set.

## 3. Architecture

```mermaid
flowchart LR
  A[Agent + tools] --> M[Resource monitor]
  M --> D[(SQLite measurements)]
  D --> E[Export: aggregated snapshot CSV]
  E --> T[Training pipeline]
  T --> S[(Model store: joblib + metadata JSON)]
  S --> P[predictor module]
  P --> API[FastAPI]
  API --> W[Web page: uk / en]
  E --> API
```

Layers:
1. Measurement (existing): agent, monitor, collection scripts, SQLite.
2. Data: aggregated snapshot (CSV) is the only data the app needs.
3. Training: reusable script that reads a snapshot and writes models plus metadata.
4. Prediction core: `predictor` module with pure functions, no web code.
5. API: FastAPI exposes the core.
6. Web page: static HTML + JavaScript served by FastAPI; talks to the API only.

Key rule: the web page and the API contain no model logic.

## 4. Technology choices

| Concern | Choice | Alternatives | Reason |
|---|---|---|---|
| API | FastAPI + Uvicorn | Flask | typed schemas, automatic docs (/docs) |
| Web page | static HTML + vanilla JS + Chart.js | Streamlit, React | no build step, one container, small |
| i18n | JSON dictionaries (uk.json, en.json), language switch | gettext | simple |
| ML | scikit-learn, XGBoost | LightGBM | already used in the study |
| Explanations | XGBoost native TreeSHAP (pred_contribs) | shap library | shap cannot read xgboost 3.x models |
| Model store | joblib + metadata JSON (metrics, training ranges, feature list, versions) | ONNX | enough for this size |
| Validation | pydantic models in FastAPI | manual | input range checks |
| Tests | pytest + FastAPI TestClient | none | cheap safety net |
| Packaging | Dockerfile + docker compose | venv only | reproducible portfolio demo |

## 5. Data and model artifacts

In the repository: code, small model files, metadata JSON, aggregated snapshot
(`data_snapshots/`, long text columns removed).
Not in the repository: benchmark.db, logs, exports, thesis working files.

Models (scenario B features: model name, model size in B params, task type, prompt length,
num_ctx, concurrency, cold start):
- total_time_s, ollama_ram_peak_mb, gpu_mem_peak_mb: best algorithm per target;
- cpu_mean: shown only as a range with a warning (R2 about 0.18);
- strict success: estimated from measured rates per model and task type.

## 6. Interfaces

API:
- `GET /health`, `GET /meta` (models, ranges, metrics, versions);
- `POST /predict` -> predictions, error bands, SHAP top features, warnings;
- `GET /compare` -> per-model table from snapshot;
- `POST /recommend` -> models satisfying constraints, ranked by success per second;
- `POST /retrain` -> retrain from the snapshot or an uploaded CSV with the same schema,
  returns new metrics (guarded: validates schema, keeps the previous models as backup).

Web page sections: Calculator, Comparison, Recommendation, Retraining, About
(architecture, limits). Language switch uk/en in the header.

## 7. Validity limits and risks

- Valid only for the measured models (1.7B, 3B, 8B) and one laptop.
- Ollama version: Ollama updated itself between experiments and its version was not
  logged per run. The documents mention 0.40.13, 0.40.15 and 0.40.16; the current
  version is 0.40.17. Known: 0.40.13 for experiment_1 and the model screening, 0.40.15
  for the experiment_2 granite4.1:8b session; not recorded (Ollama auto-updates) for the granite4.1:3b
  and lfm3:1.7b sessions. An unlogged update is a possible factor in the CPU drift
  within sessions (about -11 to -13 % from pass 1 to pass 6), not a confirmed cause.
- Leave-one-model-out showed predictions do not transfer to unseen model sizes; the UI
  must say so and block extrapolation outside the training ranges.
- CPU is not predictable before a run; num_ctx 512 is excluded (prompt truncation).
- GPU memory is almost constant; its high R2 carries little information.
- Risks: scope (mitigated by phases), retraining on bad data (schema checks, backup).

## 8. Implementation plan (one issue and PR each)

Phase 1 (MVP):
1. Design document and repository layout (app/, src/predictor, models/, tests/).
2. Training pipeline: snapshot -> models + metadata.
3. Predictor module + tests.
4. FastAPI: /health, /meta, /predict.
5. Web page: calculator, uk/en.

Phase 2:
6. /compare and /recommend + pages.
7. SHAP explanation in /predict and on the page.
8. About page with the diagram and limits.

Phase 3:
9. /retrain with schema validation.
10. Dockerfile + compose, README with screenshots.
