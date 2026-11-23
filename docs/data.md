# Data: database schema and experiment names

All measurements are stored in SQLite, `results/benchmark.db` (not tracked by git).
The schema is defined in `src/db.py` (`SCHEMA`); columns added later are listed in
`ADDED_COLUMNS` and are created automatically on first connect. Set
`MASTERPROJECT_DB` to use another database file (tests do this).

## Tables

### `experiments`

One row per named experiment.

| Column | Meaning |
|---|---|
| `experiment_id` | Primary key |
| `name` | Unique experiment name (see below) |
| `created_at` | When the experiment row was created |
| `description` | Design of the experiment (grid, factors), written by the collection script |
| `started_at`, `finished_at` | First session start, grid completion |
| `notes` | One summary line per collection session (runs, valid, why it stopped) |

### `runs`

One row per agent run. In experiment_2 one row per request: a group of
`concurrent_requests` requests is started together and every request gets its own row.

| Group | Columns |
|---|---|
| Identity | `run_id`, `experiment_id`, `timestamp`, `session_id`, `combo_key`, `pass_number`, `block_order` |
| Settings | `model`, `task_type`, `prompt_variant`, `prompt_length`, `padding_words`, `num_ctx`, `num_ctx_effective`, `num_predict`, `temperature`, `max_steps`, `think`, `concurrent_requests`, `cold_start` |
| Group (experiment_2) | `group_key`, `request_index`, `start_offset_s`, `group_wall_s` |
| Agent result | `steps`, `tool_calls`, `tool_call_args` (JSON), `output_tokens`, `prompt_tokens`, `task_text`, `final_answer`, `success`, `success_strict` |
| Timing | `total_time_s`, `tokens_per_s`, `load_duration_s`, `prompt_eval_duration_s`, `eval_duration_s` |
| System resources | `cpu_mean`, `cpu_peak`, `ram_mean_mb`, `ram_peak_mb`, `system_ram_start_mb` |
| Ollama resources | `ollama_cpu_mean`, `ollama_cpu_peak`, `ollama_ram_mean_mb`, `ollama_ram_peak_mb`, `ollama_ram_start_mb` |
| GPU | `gpu_mean`, `gpu_peak`, `gpu_mem_mean_mb`, `gpu_mem_peak_mb` |
| Background load | `background_cpu_percent`, `background_cpu_corrected`, `background_ram_free_mb`, `valid` |

- **`valid`:** 1 when the background CPU before the run was below 15 %. `collect.py` and
  `collect2.py` use the corrected value (system CPU minus Ollama, this project's Python
  processes and Claude Code); the early scripts use the raw value. Analysis uses only
  `valid = 1` rows.
- **`success`:** the final answer contains the expected value.
  **`success_strict`:** `success` and the tools were used as intended for the task type
  (see README, "Cold-start series").
- In experiment_2, resource columns are measured for the whole group and copied to each
  of its rows, so ML cross-validation is grouped by `group_key`.
- The Ollama version is not stored per run (see `docs/design.md`, section 7).

## Experiment names

| Name | Script | What it is | Used in the thesis |
|---|---|---|---|
| `pilot` | early steps (migrated, `src/archive/migrate_db.py`) | Benchmark and agent runs before the background-load check; all `valid = 0` | no |
| `model_compare`, `qwen_nothink_rerun` | `run_agent_tasks.py`, `compare.py` | First model and prompt comparison | context only |
| `model_select_probe`, `model_select`, `model_select_v2` | `model_select.py` | Choice of the agent model for experiment_1 (see `docs/model_selection.md`) | model choice |
| `dry_run`, `check_5` | `collect.py` | Short test sessions of the experiment_1 collector | no |
| `experiment_1` | `collect.py` | granite4.1:3b, 810 runs over task type, `num_ctx`, max tokens, prompt length | yes |
| `dry_run_2`, `dry_run_3` | `collect2.py` | Short test sessions of the experiment_2 collector | no |
| `model_screening` | `model_select.py` | Six candidate models screened for experiment_2 | model choice |
| `experiment_2` | `collect2.py` | Three models (lfm3:1.7b, granite4.1:3b, granite4.1:8b), 1134 requests each, one session per model | yes, main data |
| `cold_start_<n>` | `cold_start.py` | Optional cold-start series (model unloaded before every run) | not run |

Within `experiment_2` the three model sessions are told apart by `model` and
`session_id`; logs are `results/logs/experiment_2_<model>.log`.

## Derived files

| File | Made by | Tracked by git |
|---|---|---|
| `results/runs.csv` | `src/export.py` | no |
| `results/exports/<experiment>.csv`, `all_experiments.xlsx` | `src/export.py`, `src/report_exp2.py` | no |
| `results/exports/experiment_<n>_analysis.csv` | `src/export.py --analysis-experiment experiment_<n>` (valid rows, no long texts) | no |
| `results/exports/model_metrics*.csv` | `src/train.py`, `src/train2.py` | no |
| `data_snapshots/experiment_2_snapshot.csv` | `src/build_snapshot.py` (whitelisted columns, valid rows, no ids or texts) | yes |
| `models/*.joblib`, `models/metadata.json` | `src/train_models.py` | yes |
| `results/figures/*.png` | `src/analyze.py`, `src/train.py`, `src/analyze2.py`, `src/drift_check.py`, `src/train2.py`, `src/shap_exp2.py` | yes |

`models/metadata.json` is the single source for the metrics of the shipped models
(R², MAE, RMSE per target), the snapshot size used (`snapshot.rows_used`,
`snapshot.groups_used`) and the excluded values (`snapshot.excluded_num_ctx`).
