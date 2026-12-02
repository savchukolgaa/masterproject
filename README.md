# System for Predicting Hardware Resource Usage (CPU, RAM, GPU) by a Local SLM Agent Using Small Language Models

Master's thesis project.

## Goal

Collect CPU, memory, GPU, and timing metrics while an LLM-based AI agent runs locally, then use machine learning to analyze and predict how many resources the agent will use for a given task.

## Pipeline

Each stage reads the output of the one before. Collection needs Ollama and takes hours;
everything from the snapshot on runs without Ollama or the database.

| # | Stage | Command | Output |
|---|---|---|---|
| 1 | Model choice | `src/model_select.py`, `src/compare.py` | experiments `model_select*`, `model_screening`; [docs/model_selection.md](docs/model_selection.md) |
| 2 | Collection: experiment_1 | `src/collect.py --experiment experiment_1` | `results/benchmark.db` (810 runs, granite4.1:3b) |
| 3 | Collection: experiment_2 | `start_exp2_<model>.bat` (runs `src/collect2.py`) | `results/benchmark.db` (3 × 1134 requests) |
| 4 | Export | `src/export.py --analysis-experiment experiment_<n>` | `results/exports/experiment_<n>_analysis.csv` |
| 5 | Analysis: experiment_1 | `src/analyze.py`, `src/train.py` | figures 1-7, `results/exports/model_metrics.csv` |
| 6 | Analysis: experiment_2 | `src/analyze2.py`, `src/drift_check.py`, `src/train2.py`, `src/shap_exp2.py` | figures 8-15, `results/exports/model_metrics_exp2.csv` |
| 7 | Snapshot | `src/build_snapshot.py` | `data_snapshots/experiment_2_snapshot.csv` (tracked) |
| 8 | Models | `src/train_models.py` | `models/*.joblib`, `models/metadata.json` (tracked) |
| 9 | App | `docker compose up` or `uvicorn app.main:app` | web page and API (see below) |

Database tables and experiment names: [docs/data.md](docs/data.md). Design and limits:
[docs/design.md](docs/design.md). Stage-by-stage log: [docs/lab_notebook.md](docs/lab_notebook.md).

## Results

Models shipped in the app (from `models/metadata.json`): experiment_2 snapshot without
`num_ctx` 512, 2268 rows in 972 groups, nested CV grouped by `group_key` (5 outer, 3 inner
folds). The best algorithm per target is XGBoost.

| Target | R² | MAE | Shown as |
|---|---|---|---|
| `total_time_s` | 0.88 ± 0.01 | 6.78 s | value ± MAE |
| `ollama_ram_peak_mb` | 0.99 ± 0.00 | 135.4 MB | value ± MAE |
| `gpu_mem_peak_mb` | 0.98 ± 0.00 | 1.01 MB | value ± MAE |
| `cpu_mean` | 0.16 ± 0.06 | 3.67 % | range only |

- **Time and Ollama RAM are predictable before a run** from the model, task type,
  context size, concurrency and prompt length. By SHAP (scenario B), the model drives
  RAM; task type, model and concurrency drive time.
- **CPU load is not predictable before a run.** Within a session it drifts by about
  -11 to -13 % from the first to the last pass; in the study evaluation (all rows) adding
  the pass number raises R² from 0.18 to 0.51 (scenario B+), so a large part of its
  variance comes from the session, not from the task.
- **Predictions do not transfer to an unseen model size** (leave-one-model-out), so the
  app accepts only the three measured models.

Study metrics for all scenarios (A, B, B+, with `num_ctx` 512) are in
[thesis/ml_results_uk.md](thesis/ml_results_uk.md); figures are in
[results/figures/](results/figures/).

## Quick start: the prediction app in Docker

The web app predicts time, Ollama RAM, GPU memory and CPU load of a local LLM agent
from its settings, with error bands, SHAP explanations, model comparison and
recommendations (uk/en). It runs in one container with no external services: no Ollama,
no database, only the committed models and the aggregated snapshot.

```powershell
docker compose up --build -d     # build and start
```

- Web page: http://127.0.0.1:8000/ (Ukrainian by default, `?lang=en` for English).
- API docs: http://127.0.0.1:8000/docs. Health: http://127.0.0.1:8000/health.
- `docker compose logs -f` shows the log; `docker compose down` stops the app.

**Retraining in Docker.** `POST /retrain` retrains the models from the bundled snapshot,
or from an uploaded CSV with the snapshot columns (see [Retraining](#retraining-srcretrainpy)
and [app/README.md](app/README.md#retraining)). It takes about 15 minutes in the container on the thesis laptop.

```powershell
curl.exe -X POST http://127.0.0.1:8000/retrain                           # bundled snapshot
curl.exe -F "file=@my_snapshot.csv" http://127.0.0.1:8000/retrain         # your data
```

- The models live in the named volume `models`, so retrained models survive restarts.
- `docker compose down -v` deletes the volume and goes back to the committed models.
- Backups (`results/backups/`) and uploaded CSVs stay inside the container and are lost
  when it is removed.

**What is in the image.** `.dockerignore` is a whitelist: only `app/`, `src/`, `models/`,
`data_snapshots/experiment_2_snapshot.csv` and `requirements-app.txt` are copied. No
`*.db`, logs, exports or raw data (`tests/test_docker.py` checks this). The image
installs `requirements-app.txt`, pinned to the library versions in
`models/metadata.json`, with the CPU-only `xgboost-cpu` wheel (~800 MB image).

### Screenshots

Taken from the app running in Docker (`docker compose up`), Ukrainian UI.

**Calculator:** prediction with error bands, strict success and SHAP explanations
(English version: [calculator_en.png](docs/images/calculator_en.png)).

![Calculator](docs/images/calculator.png)

**Compare:** measured runs of the three models under the same conditions.

![Compare](docs/images/compare.png)

**Recommend:** models that fit RAM, time and strict-success limits.

![Recommend](docs/images/recommend.png)

**About:** architecture, layers, validity limits and risks.

![About](docs/images/about.png)

### Validity limits

The predictions are only as general as the measurements behind them
(see `docs/design.md`, section 7):

- **Measured models only:** lfm3:1.7b-q4_K_M, granite4.1:3b, granite4.1:8b. Leave-one-model-out
  showed that predictions do not transfer to unseen model sizes, so other models are
  rejected.
- **One laptop:** i7-8565U, 16 GB RAM, GTX 1050 Max-Q (2 GB), Windows 11, Ollama 0.40.x.
  Other hardware needs new measurements and `/retrain`.
- **Inside the training ranges only:** values outside them are rejected (422). Unmeasured
  values inside a range (e.g. `num_ctx` 4096) are interpolated and flagged.
- **`num_ctx` 512 is excluded:** prompts were truncated at that size.
- **CPU load is not predictable** before a run: `cpu_mean` is shown only as a range.
- **GPU memory is almost constant** per model: its high R² carries little information.
- Every prediction carries the cross-validated error band (± MAE) and R².

## Hardware

| Component | Specification |
|-----------|---------------|
| CPU       | Intel Core i7-8565U |
| RAM       | 16 GB |
| GPU       | NVIDIA GeForce GTX 1050 Max-Q (2 GB VRAM) |
| OS        | Windows 11 |

## Tools

- **Python 3.10.2**
- **Ollama**: local LLM runtime. It updates itself and its version was not logged per
  run: 0.40.13 for experiment_1 and the model screening, 0.40.15 for the experiment_2
  granite4.1:8b session, not recorded (Ollama auto-updates) for the granite4.1:3b and lfm3:1.7b sessions
  (see [docs/design.md](docs/design.md#7-validity-limits-and-risks))
- **granite4.1:3b**: the agent model, chosen for the thesis
  (see [docs/model_selection.md](docs/model_selection.md))
- **llama3.2:3b**: the baseline model from the early steps
- **ollama** (Python library): client for the Ollama API
- **psutil**: system resource monitoring
- **pandas**: data processing and analysis

## Project Structure

```
src/             measurement and analysis scripts (see Pipeline)
src/archive/     scripts no longer used (one-off migration)
src/predictor/   prediction core (pure functions, no web code)
app/             FastAPI app and static web page (uk/en)
Dockerfile, compose.yaml, .dockerignore, requirements-app.txt
                 container for the app (see Quick start)
models/          trained models + metadata JSON
data_snapshots/  aggregated snapshot CSV for training and the app
tests/           pytest tests
data/            collected raw data (not tracked by git)
results/         benchmark.db, logs/ and exports/ (not tracked); figures/ (tracked)
docs/            design, data schema, model selection, lab notebook
docs/plans/      implementation plan per GitHub issue
thesis/          thesis text and context notes (Ukrainian)
start_exp2_*.bat start one experiment_2 model session; status_exp2.bat shows progress
```

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Commands per pipeline stage. Never start a collection while another one runs.

### Early steps and experiment_1 (stages 1-2, 4-5)

```powershell
python src/benchmark_test.py --experiment NAME   # single-prompt benchmark
python src/run_agent_tasks.py --experiment NAME [--model MODEL] [--prompt default|strong]
                                                 # agent on 6 tasks (types a, b, c)
python src/compare.py --experiment NAME [--valid-only]  # compare model/prompt configs
python src/model_select.py --model MODEL [--think-off] --experiment NAME  # selection test
python src/model_select.py --report --experiment NAME
python src/export.py                             # runs -> results/runs.csv + summary
python src/collect.py --experiment experiment_1 [--hours 8] [--limit N]  # data collection
python src/export.py --analysis-experiment experiment_1  # -> results/exports/experiment_1_analysis.csv
python src/analyze.py                            # data checks, descriptive stats, figures 1-4
python src/train.py                              # scenarios A/B, figures 5-7, model_metrics.csv
```

`collect.py` runs granite4.1:3b over a grid of 810 combinations:

- the 30 tasks (10 phrasings per type)
- × `num_ctx` (1024, 2048, 4096)
- × max response tokens (128, 256, 512)
- × prompt length (short, or medium/long with neutral padding text)

It uses temperature 0.7 and does one request at a time.

- **Passes:** the grid runs in 10 passes. Each pass runs all 81 settings combinations
  once, with one phrasing per task type. Runs are grouped into one block per `num_ctx`
  and shuffled inside each block, and the block order is random for each pass. Ollama
  reloads the model when `num_ctx` changes, so grouping keeps cold starts rare.
  Each run stores `pass_number` and `block_order`.
- **Background load:** before each run, the script waits up to 30 s for background CPU
  to drop below 15 %. Background CPU here means system CPU minus Ollama, this project's
  Python processes and Claude Code. Both the raw value (`background_cpu_percent`) and
  the corrected value (`background_cpu_corrected`) are stored. `valid = 1` when the
  corrected value is below 15 %.
- **Resume:** re-running with the same experiment name skips combinations that are
  already saved.
- **Stop:** a session ends after `--hours`, when the grid is done, or on a stop request.
  At the end it prints the runs done, the valid count and the runs per task type.
- **Sleep:** Windows idle sleep is blocked while it runs. Closing the lid still puts
  the laptop to sleep.

### Overnight collection

Start detached. The process keeps running after the terminal or Claude Code is closed:

```powershell
powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Experiment experiment_1 -Hours 8
```

Run the same command the next night to continue where it stopped.

Check progress:

```powershell
Get-Content results\logs\experiment_1.log -Tail 20 -Wait   # live log (Ctrl+C stops watching only)
venv\Scripts\python.exe src\collect.py --status --experiment experiment_1
```

Stop safely. The current run finishes and is saved first, which can take up to about
2 minutes:

```powershell
powershell -ExecutionPolicy Bypass -File src\stop_collection.ps1 -Experiment experiment_1
```

### experiment_2 (`collect2.py`, stages 3-4, 6)

**Factors:**
- **Model:** lfm3:1.7b-q4_K_M (thinking off), granite4.1:3b, granite4.1:8b, chosen by
  the model screening (see [docs/model_selection.md](docs/model_selection.md))
- **`concurrent_requests`:** 1, 2, 4
- **`num_ctx`:** 512, 2048, 8192
- **Task type:** a, b, c
- **Prompt length:** short, medium, long

**Fixed settings:** `num_predict` 512, temperature 0.7.

**Groups and rows:** one group sends `concurrent_requests` requests at the same time,
each with a different phrasing. Each request is stored as its own row, with its own
time, tokens and Ollama timings. Each row also stores system RAM and Ollama RAM at the
start of the group.

**Concurrency:** Ollama runs with 1 parallel slot (the default), so concurrent requests
queue on the server.

**Context size:** `num_ctx_effective` stores the context size Ollama actually loaded.

**One session per model:** every model gets the same full grid:
- 6 passes × 81 combinations = 486 groups, or 1134 requests per model.
- The same groups, phrasings and order for every model.

Within a pass, groups are blocked by `num_ctx`. They are shuffled inside each block, and
the block order is random for each pass.

**Storage and resume:** all three models are stored in `experiment_2`, told apart by the
`model` column. Resume works per model.

**Running:** run one model per night. Only one session can run at a time.

| Model | Start file | `-Hours` | Estimate |
|---|---|---|---|
| granite4.1:3b | `start_exp2_granite3b.bat` | 4 | ~3.1 h |
| lfm3:1.7b | `start_exp2_lfm3.bat` | 6 | ~4.8 h |
| granite4.1:8b | `start_exp2_granite8b.bat` | 11 | ~8.5 h |

`status_exp2.bat` shows progress per model and the last log lines. If a session hits its
time limit, start the same .bat again and it continues where it stopped.

```powershell
venv\Scripts\python.exe src\collect2.py --estimate            # run count and time estimate per model
powershell -ExecutionPolicy Bypass -File src\start_collection.ps1 -Script collect2.py -Experiment experiment_2 -Model granite3b -Hours 4
venv\Scripts\python.exe src\collect2.py --status --experiment experiment_2
powershell -ExecutionPolicy Bypass -File src\stop_collection.ps1 -Experiment experiment_2
```

The `-Model` values are `lfm3`, `granite3b` and `granite8b`.

**Per-session details:**
- **Log:** each model session writes to `results/logs/experiment_2_<model>.log`.
- **Session id:** every row is stamped with a new `session_id`.
- **End-of-session report:** `src/report_exp2.py` runs automatically. It appends a
  summary to the log (runs done / 1134, valid, per task type and `num_ctx`, background
  CPU, cold starts, start and end) and exports
  `results/exports/experiment_2_<model>.csv` without the long text columns.

Run the report by hand: `venv\Scripts\python.exe src\report_exp2.py --model granite8b`.

**Analysis of experiment_2** (after `python src/export.py --analysis-experiment experiment_2`):

```powershell
venv\Scripts\python.exe src\analyze2.py                     # per-model summary, efficiency metrics, figures 9-12
venv\Scripts\python.exe src\drift_check.py --model lfm3     # pass 1 vs 6 drift (also granite3b, granite8b)
venv\Scripts\python.exe src\train2.py                       # ML: grouped CV, scenarios B/B+, leave-one-model-out
venv\Scripts\python.exe src\shap_exp2.py                    # SHAP for the best tree model per target
```

### Prediction models (snapshot -> models, stages 7-8)

```powershell
venv\Scripts\python.exe src\build_snapshot.py   # experiment_2_analysis.csv -> data_snapshots/experiment_2_snapshot.csv
venv\Scripts\python.exe src\train_models.py     # snapshot -> models/*.joblib + models/metadata.json
```

- The snapshot keeps only the scenario B features, the targets, `group_key`,
  `success_strict` and `pass_number`. Only valid runs are kept, with no ids, timestamps
  or texts.
- `train_models.py` runs the grouped CV of `train2.py` for each target and keeps the
  algorithm with the best R². It then refits that model on all rows.
- `num_ctx` 512 is excluded by default. `--exclude-num-ctx ""` keeps every row and
  reproduces the study metrics.
- `metadata.json` stores the CV metrics, training ranges, feature list and package
  versions. `cpu_mean` is marked `range_only`.

### Predictor module (`src/predictor`)

```python
from predictor import Config, InvalidInput, load_store, predict

store = load_store()  # models/ + metadata.json + strict-success rates from the snapshot
result = predict(store, Config("granite4.1:8b", "b_one_tool", "medium", 2048, 1, 0))
result.to_dict()      # targets (value, low, high = value ± CV MAE), strict_success, warnings
```

- Unseen models or values, out-of-range numbers and `num_ctx` 512 raise `InvalidInput`
  (`.errors`). Values inside the range that were not measured (e.g. `num_ctx` 4096) are
  predicted with an `interpolated` warning.
- `cpu_mean` is returned only as a range (`value` is `None`).
- Strict success is the measured rate per model and task type.
- Each target (except `cpu_mean`) has an `explanation`: XGBoost native TreeSHAP
  (`pred_contribs`) per input feature, one-hot columns summed back into the original
  feature, sorted by absolute contribution; `base_value + sum(contributions) == value`.
- Warnings and errors carry a stable `code` for UI translation.

### API (`app/`)

```powershell
venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Web page (calculator, uk/en) at http://127.0.0.1:8000/, interactive API docs at
http://127.0.0.1:8000/docs. See [app/README.md](app/README.md).

### Retraining (`src/retrain.py`)

```python
from retrain import retrain, restore_backup

retrain()                                 # from data_snapshots/experiment_2_snapshot.csv
retrain(open("my_snapshot.csv", "rb").read())  # from a CSV with the snapshot schema
restore_backup()                          # put the previous models back
```

- The CSV must have exactly the snapshot columns (see `build_snapshot.SNAPSHOT_COLUMNS`).
  Only the measured models, known task types and prompt lengths are accepted. Integer
  columns must hold integers and targets must be >= 0. At least 50 groups are needed
  after `num_ctx` 512 is excluded. Otherwise `SchemaError` (`.errors`) is raised and
  nothing changes.
- Training runs in `models/.staging/`. The new models must load and predict finite
  values before they replace the live ones.
- The previous models are copied to `results/backups/models_previous/` (one generation).
  If the swap fails, they are restored.
- Uploaded snapshots are saved as `data_snapshots/uploaded_<hash>.csv` (gitignored).
- The result holds the previous and the new metrics for each target.
- Over HTTP: `POST /retrain` (see [app/README.md](app/README.md)).

### Cold-start series (run separately, only when needed)

```powershell
venv\Scripts\python.exe src\cold_start.py --experiment cold_start_1
```

This runs 10 tasks per `num_ctx` and unloads the model before every run.

Two success metrics are stored per agent run:

- `success`: the final answer contains the expected value.
- `success_strict`: `success` and the tools were used as intended for the task type.
  Type a must make no tool calls. Type b must make exactly one call, to the right tool.
  Type c must call `search_documents` and then, in a later step, `calculator` with a
  result equal to the expected value.

For `qwen3:4b`, thinking is turned off with `think=False` plus Qwen3's `/no_think`
switch in the user message. With Ollama 0.40.13, `think=False` alone does not stop the
model from using up the 256-token limit on reasoning before it calls a tool.

Before each run, `benchmark_test.py` and `run_agent_tasks.py` wait up to 60 s for raw
background CPU < 15 %. If the threshold is not reached, the run still happens but is
stored with `valid = 0`.

## Data

Results are stored in SQLite (`results/benchmark.db`, not tracked by git):

- `experiments`: `experiment_id`, `name`, `created_at`, `description`, `started_at`,
  `finished_at`, `notes` (one summary line per collection session)
- `runs`: one row per run (task type, tokens, steps, tool calls, success, timing,
  system/Ollama/GPU resource usage, background load before the run, `valid`)

Runs recorded before the background-load check are in experiment `pilot` with `valid = 0`.
Full column list, experiment names and derived files: [docs/data.md](docs/data.md).
