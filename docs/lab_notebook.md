# Lab Notebook

An ordered log of the work, by stage. No calendar dates; stages are in the order they
were done.

## Stage 1. Hardware and software setup

- Laptop: Intel i7-8565U, 16 GB RAM, NVIDIA GTX 1050 Max-Q (2 GB VRAM), Windows 11.
- Python 3.10.2 in a venv; Ollama 0.40.13 as the local LLM runtime.
- First benchmark with llama3.2:3b (`src/benchmark_test.py`).
- Monitoring (`src/monitor.py`): psutil plus nvidia-smi every 0.5 s in a background
  thread. It records system CPU/RAM, Ollama process CPU/RAM and GPU load/memory, as mean
  and peak.
- Storage: SQLite (`results/benchmark.db`) with an `experiments` and a `runs` table.
- Agent (`src/agent.py`): Ollama tool calling, at most 5 steps. Tools: `calculator` (safe
  AST evaluation) and `search_documents` (keyword search over local text files).
- Task types: a (no tool), b (one tool), c (search, then calculator).
- Background-load control: before each run, wait until background CPU is below 15 %. Runs
  above it are stored with `valid = 0`. Early runs made before this check are kept in
  experiment `pilot` with `valid = 0`.
- **Decision:** two success metrics. `success` means the answer is correct.
  `success_strict` means correct *and* tools used as intended. **Reason:** small models
  often guess the answer without using the tool, which `success` alone hides.

## Stage 2. Model selection

- Compared llama3.2:3b, qwen3:4b, qwen3.5:4b-q4_K_M and granite4.1:3b on 30 tasks
  (10 phrasings per type), using a criterion fixed before the test.
- qwen3:4b was dropped: on this Ollama version its reasoning leaks into the answer even
  with thinking turned off.
- **Decision:** granite4.1:3b (93 % strict success vs 87 % for qwen3.5:4b). **Reason:** it
  had the highest strict success and is fast. Details in `docs/model_selection.md`.

## Stage 3. experiment_1

- `src/collect.py`: granite4.1:3b over a grid of 810 combinations (30 tasks × num_ctx
  1024/2048/4096 × num_predict 128/256/512 × prompt length short/medium/long),
  temperature 0.7.
- Order: 10 passes. Runs are blocked by num_ctx and shuffled inside blocks, and the block
  order is random for each pass. **Reason:** few cold starts, and no time drift tied to a
  single factor.
- Background CPU is corrected by subtracting Ollama, the project's Python processes and
  Claude Code from system CPU.
- Result: **810 / 810 valid runs, about 2.5 h, 27 cold starts.**

## Stage 4. Analysis and ML

**EDA findings** (`src/analyze.py`, figures 1–4):
- task_type drives time and steps; type c is the slowest.
- num_predict has no effect: answers are short and never reach the limit.
- GPU memory depends only on num_ctx.
- steps and tool_calls are collinear.
- cpu_mean = 0 in 8 very short runs (< 1.5 s, fewer than 3 samples).
- System RAM drifts upwards over a session (about 8.3 → 13.1 GB).

**ML** (`src/train.py`):
- Targets total_time_s and cpu_mean; models linear regression, Random Forest and XGBoost.
- Validation: nested CV, 5 outer folds with a grid search on 3 inner folds.
- **Scenario A** (with prompt_tokens):
  - Time: R² 0.90 (XGBoost), MAE 1.1 s.
  - CPU: R² 0.50.
- **Scenario B** (only features known before the run: task_type, prompt_length, num_ctx,
  cold_start):
  - Time: R² 0.78, MAE 1.9 s.
  - CPU: R² 0.14.
- Permutation importance (B): task_type dominates both targets; cold_start is second
  for CPU.
- **Conclusion:** time can be predicted before a run; CPU mostly cannot. Most of the CPU
  signal in scenario A came from prompt_tokens, which is known only after the run.

## Stage 5. experiment_2 preparation

- `src/collect2.py`: factors are model, concurrent_requests 1/2/4, num_ctx 512/2048/8192,
  task_type and prompt length. num_predict is 512 and temperature 0.7.
- Each request in a group is stored as its own row, with Ollama load, prompt and eval
  timings.
- Found: qwen3.5 has a minimum context of 2048, so `num_ctx_effective` is recorded. Cold
  start is taken from Ollama's load_duration instead of a pre-check.
- **Decision:** keep 1 Ollama parallel slot (requests queue). **Reason:** this is the
  default configuration and fits 2 GB of VRAM.
- Dry test done (10 groups, 22 requests). Option A chosen: full run, about 14.5 h.

## Stage 6. Topic change after supervisor feedback

- New working topic: *Evaluating the functional efficiency of small language models for
  predicting hardware resource consumption (CPU, RAM, GPU) by a local LLM agent*
  (see `docs/topic_and_plan.md`).
- Final official title: *System for Predicting Hardware Resource Usage (CPU, RAM, GPU) by a Local SLM Agent Using Small Language Models* («Система прогнозування використання апаратних ресурсів (CPU, RAM, GPU) засобами малих мовних моделей локальним SLM агентом»).
- Supervisor: SLMs up to 8B are acceptable, models under 1B are not mandatory, and the
  student chooses the resources.
- **Decision:** before experiment_2, run a model screening to choose a representative set
  of 4–5 models (sizes 1–8B, different vendors) instead of one winner. experiment_2 waits
  for it (issues #4 and #11).
- **Decision:** add functional-efficiency metrics: success per second, success per GB RAM,
  and tokens per second per GB (issue #12).
- Screening candidates: lfm3:1.7b, llama3.2:3b, phi4-mini:3.8b, granite4.1:3b,
  qwen3.5:4b, granite4.1:8b.
- Inclusion rule, fixed before the test: fits in 16 GB, strict success >= 30 %, spread
  across sizes and vendors, at most 5 models.
- Setup: 30 tasks per model, temperature 0, experiment `model_screening`.

## Stage 7. Model screening

- Pulled lfm3:1.7b and phi4-mini:3.8b.
- A probe showed that lfm3's thinking can be turned off (`think=False` gives an empty
  thinking channel), so llama3.2:1b was not needed.
- Qwen's `/no_think` text switch is now added only for qwen models.
- Results (strict overall):
  - granite4.1:3b: 93 %
  - qwen3.5:4b: 87 %
  - granite4.1:8b: 83 %
  - lfm3:1.7b: 63 %
  - llama3.2:3b: 37 %
  - phi4-mini:3.8b: 33 %
- All six pass the rule, so one had to be dropped.
- **Decision:** drop phi4-mini:3.8b. **Reasons:**
  - It never completed a tool call: it writes the call as text, and Ollama does not parse
    that format.
  - It has the lowest score.
  - Its size is covered by qwen3.5:4b.
- Final set for experiment_2: lfm3:1.7b, llama3.2:3b, granite4.1:3b, qwen3.5:4b and
  granite4.1:8b. Details are in `docs/model_selection.md`.
- The screening ran under heavy background load (all runs `valid = 0`), so its time and
  RAM values are rough.

## Stage 8. Final model set and experiment_2 dry test

- **Decision:** the author reduced the final set to 3 models: lfm3:1.7b, granite4.1:3b and
  granite4.1:8b. It keeps the 1.7B–8B range and the granite 3B vs 8B same-family
  comparison. qwen3.5:4b, llama3.2:3b and phi4-mini:3.8b stay in the screening results only.
- `MODELS` in collect2.py is updated. granite4.1:8b still runs in every third pass.
- **Dry test** (`dry_run_3`): 10 groups, 22 requests, no errors, all factor levels
  covered.
- **Finding:** at `num_predict` 512, lfm3:1.7b writes about 5× as many output tokens as
  granite4.1:3b and often restates the question first. It is therefore about 1.65×
  slower per request, even though its token rate is about 2× higher.
- **Estimate:** 1134 groups, 2646 requests, about 11 h, which is more than one 8 h night.
  The collector resumes where it stopped.

## Stage 9. experiment_2: same grid for every model, one session per model

- **Decision:** every model gets the same full grid: 6 passes, 486 groups, 1134 requests.
  The "8B in every third pass" rule is removed. **Reason:** the models become directly
  comparable, with the same groups, phrasings and order and a balanced design.
- **Decision:** each model runs as its own session, one per night, all stored in
  `experiment_2` and told apart by the `model` column. Resume works per model.
- Added `--model` to collect2.py and `-Model` to start_collection.ps1, plus the start
  files `start_exp2_granite3b.bat`, `start_exp2_lfm3.bat`, `start_exp2_granite8b.bat` and
  `status_exp2.bat`.
- **Fix:** the "already running" check recognised only `collect.py`, so a running
  `collect2.py` session was not detected. It now matches both scripts.
- **Estimate for granite4.1:8b at 1134 requests: about 8.5 h.**
  - It uses the dry_run_3 ratio of 3.1× granite4.1:3b. That comes from the only
    like-for-like pair, b_one_tool warm time: 17.5 s vs 5.6 s.
  - With other ratios the estimate ranges from 7.6 h (screening, 2.7×) to 9.8 h
    (dry_run_2, 3.6×).
  - It does not reliably fit an 8 h night, so the session is allowed 11 h. Anything
    left over resumes the next night.
- **Other estimates:** granite4.1:3b about 3.1 h, lfm3:1.7b about 4.8 h.

## Stage 10. Training pipeline for the prediction app (#22)

- `src/build_snapshot.py` writes `data_snapshots/experiment_2_snapshot.csv`. It has
  3402 valid rows and 13 whitelisted columns, with no ids, timestamps or texts.
- `src/train_models.py` reuses the grouped CV of `train2.py` (scenario B). It keeps the
  best algorithm per target by mean R² and refits it on all rows. It writes
  `models/<target>.joblib` (about 42 KB each) and `models/metadata.json`.
- **Reproduction check:** with every num_ctx kept, all 12 target × algorithm metrics
  match `model_metrics_exp2.csv` to 4 decimals.
- **Decision:** the shipped models exclude num_ctx 512, where Ollama truncates the
  prompt. That leaves 2268 rows and 972 groups. Grouped CV, scenario B:

| Target | Best | R² | MAE |
|---|---|---|---|
| total_time_s | XGBoost | 0.88 ± 0.01 | 6.78 s |
| ollama_ram_peak_mb | XGBoost | 0.99 ± 0.00 | 135.4 MB |
| gpu_mem_peak_mb | XGBoost | 0.98 ± 0.00 | 1.01 MB |
| cpu_mean (range only) | XGBoost | 0.16 ± 0.06 | 3.67 % |

- **Finding:** without num_ctx 512, time becomes more predictable (R² 0.80 → 0.88).
  XGBoost also overtakes RandomForest for time. The truncated 512 runs were the
  noisiest part of the time data.
