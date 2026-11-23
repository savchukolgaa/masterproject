# Thesis Context: Source of Truth

This file collects every fact needed to write the thesis text. Each number comes from
the database (`results/benchmark.db`), the exports (`results/exports/`), the logs
(`results/logs/`) or the docs (`docs/`). "unknown" means the number is not available.
There are no calendar dates; the work is ordered by stages.

---

## 1. Topic, goal, object, subject, tasks

**Working topic:** *Evaluating the functional efficiency of small language models for
predicting hardware resource consumption (CPU, RAM, GPU) by a local LLM agent.*

**Supervisor's comments:**
- Small language models (SLMs) up to 8B parameters are acceptable.
- Very small models (under 1B) are not mandatory.
- The student chooses which resources to measure and predict.

**Goal:** measure how well small language models work as local tool-using agents and
how many hardware resources (CPU, RAM, GPU, time) they use. Then build machine-learning
models that predict this resource use from the run parameters.

**Object:** a local LLM agent (Ollama, tool calling) running small language models on
consumer hardware.

**Subject:** how the model, the run settings (context size, prompt length, concurrent
requests, task type) and task success relate to hardware resource consumption.

**Tasks:**
1. Build a local agent with tools and a reproducible measurement setup (CPU, RAM, GPU,
   timing, background-load control).
2. Choose candidate SLMs (1–8B, different sizes and vendors) by a criterion fixed in
   advance.
3. Collect resource and success data over a designed grid of factors.
4. Analyse the data: distributions, factor effects, data-quality issues.
5. Define functional-efficiency metrics and compare the models.
6. Train and compare prediction models (linear regression, Random Forest, XGBoost) for
   time and resource use, with and without post-run information.
7. Interpret the models (permutation importance, SHAP).
8. Draw conclusions on which models and settings are most efficient on limited hardware.

**Thesis outline:** Introduction; Ch. 1 Background; Ch. 2 Methodology; Ch. 3 Model
selection and screening; Ch. 4 Experiments and data analysis; Ch. 5 Prediction of
resource consumption; Conclusions.

---

## 2. Test bench and software

| Component | Value |
|---|---|
| CPU | Intel Core i7-8565U |
| RAM | 16 GB |
| GPU | NVIDIA GeForce GTX 1050 with Max-Q Design, 2 GB VRAM (driver 582.78 at the time of writing; driver during the experiments: unknown) |
| OS | Windows 11 Home Single Language 10.0.26200 |

**Software:**

| Software | Version |
|---|---|
| Ollama | **0.40.13** for experiment_1 and the model screening; **0.40.15** for the experiment_2 granite4.1:8b session; not recorded (Ollama auto-updates) for the granite4.1:3b and lfm3:1.7b sessions. Later versions seen: 0.40.16, current 0.40.17 |
| Python | 3.10.2 |
| ollama (Python library) | 0.6.3 |
| psutil | 7.2.2 |
| pandas | 2.3.3 |
| numpy | 2.2.6 |
| scikit-learn | 1.7.2 |
| xgboost | 3.2.0 |
| shap | 0.49.1 |
| matplotlib | 3.10.9 |
| openpyxl | 3.1.5 |

**Ollama configuration:** 1 parallel slot (default), so concurrent requests queue on the
server. Models are 4-bit (Q4_K_M).

---

## 3. Agent design (`src/agent.py`)

- **Loop:** Ollama chat with tool calling, at most **5 steps**. At each step the model
  either calls a tool or gives the final answer.
- **Tools (2):**
  - `calculator`: safe arithmetic evaluation (AST).
  - `search_documents`: keyword search over **8** short local text files about a
    fictional lab (projects, budgets, servers, publications).
- **Task types (3), 10 phrasings each, 30 tasks in total:**
  - **a_no_tool:** general-knowledge question; no tool needed.
  - **b_one_tool:** exactly one tool call needed.
  - **c_multi_tool:** search the documents, then calculate with the numbers found.
- **Default limits:** `num_ctx` 2048, `num_predict` 256 (model selection and screening).
  The experiments vary these (see sections 6 and 7).
- **Thinking:** off where the model supports it (`think=False`). The Qwen-specific
  `/no_think` switch is added only for qwen models.
- **Success metrics:**
  - `success`: the final answer contains the expected value. A response cut off at the
    token limit counts as a failure.
  - `success_strict`: `success` and the tools were used as intended:
    - a: no tool call;
    - b: exactly one call, to the expected tool;
    - c: `search_documents`, then a `calculator` call in a later step whose result
      equals the expected value.
- **Monitoring (`src/monitor.py`):** psutil + nvidia-smi every **0.5 s** in a
  background thread. It records the mean and peak of:
  - system CPU and RAM;
  - CPU and RAM of the Ollama processes;
  - GPU load and GPU memory.
- **Background-load control:**
  - Before each run or group, the collector waits up to **30 s** for the corrected
    background CPU to fall below **15 %**.
  - Corrected background CPU = system CPU minus Ollama, the project's Python processes
    and Claude Code.
  - `valid = 1` when it is below 15 %.

---

## 4. Database schema summary (SQLite, `results/benchmark.db`)

**Why SQLite:**
- a single file, no server needed, built into Python;
- every run is committed at once, so collection can resume after an interruption;
- easy SQL queries and CSV/Excel export.

**`experiments`:** `experiment_id`, `name` (unique), `created_at`, `description`,
`started_at`, `finished_at`, `notes` (one summary line per collection session).

**`runs`:** one row per run or request. Main column groups:
- **Identification:**
  - `run_id`, `experiment_id`, `timestamp`, `model`, `session_id`;
  - `combo_key` (grid combination, used to resume);
  - `pass_number`, `block_order`.
- **Factors:**
  - `task_type`, `prompt_length`, `padding_words`, `num_ctx`, `num_ctx_effective`;
  - `num_predict`, `temperature`, `concurrent_requests`, `prompt_variant`, `think`.
- **experiment_2 groups:** `group_key`, `request_index`, `start_offset_s`, `group_wall_s`.
- **Agent outcome:** `steps`, `tool_calls`, `success`, `success_strict`, `task_text`,
  `final_answer`, `tool_call_args` (JSON).
- **Tokens and timing:**
  - `prompt_tokens`, `output_tokens`, `tokens_per_s`, `total_time_s`;
  - Ollama's own `load_duration_s`, `prompt_eval_duration_s`, `eval_duration_s`;
  - `cold_start`.
- **Resources (mean / peak):**
  - system: `cpu_mean` / `cpu_peak`, `ram_mean_mb` / `ram_peak_mb`;
  - GPU: `gpu_mean` / `gpu_peak`, `gpu_mem_mean_mb` / `gpu_mem_peak_mb`;
  - Ollama processes: `ollama_cpu_mean` / `ollama_cpu_peak`, `ollama_ram_mean_mb` /
    `ollama_ram_peak_mb`;
  - at group start: `system_ram_start_mb`, `ollama_ram_start_mb`.
- **Background:** `background_cpu_percent`, `background_cpu_corrected`,
  `background_ram_free_mb`, `valid`.

**Rows per experiment (runs / valid):**

| Experiment | Runs | Valid | Purpose |
|---|---|---|---|
| pilot | 15 | 0 | first runs, before the background check |
| model_compare | 18 | 14 | first model comparison |
| qwen_nothink_rerun | 6 | 6 | qwen3:4b with thinking off |
| model_select_probe | 5 | 0 | probe of the selection test |
| model_select | 90 | 7 | model selection v1 |
| model_select_v2 | 60 | 2 | model selection v2 (30 distinct tasks) |
| dry_run | 10 | 5 | dry test of experiment_1 |
| check_5 | 5 | 5 | 5-run check before experiment_1 |
| **experiment_1** | **810** | **810** | main collection 1 |
| dry_run_2 | 22 | 22 | dry test of experiment_2 (earlier model set) |
| **model_screening** | **180** | **0** | screening of 6 models |
| dry_run_3 | 22 | 0 | dry test of experiment_2 (final model set) |
| **experiment_2** | **3402** | **3402** | main collection 2 |

---

## 5. Model selection and screening

### 5.1 First selection (single model for experiment_1)

The criterion was fixed in advance:
1. highest overall `success_strict`;
2. at least 50 % strict in every task type;
3. mean time under about 30 s.

v2 (`model_select_v2`, 30 distinct tasks, temperature 0):

| Model | Strict overall | Answer correct | Mean time (s) |
|---|---|---|---|
| **granite4.1:3b** | 93.3 % | 100 % | 8.4 |
| qwen3.5:4b-q4_K_M | 86.7 % | 96.7 % | 21.4 |

- **qwen3:4b** was excluded: on Ollama 0.40.13 its reasoning leaks into the answer even
  with thinking off.
- **llama3.2:3b** reached 33 % strict in v1.
- **Decision:** granite4.1:3b. Details are in `docs/model_selection.md`.

### 5.2 Screening for experiment_2 (`model_screening`)

**Setup:** 30 distinct tasks per model, temperature 0, `num_ctx` 2048, 256 tokens per
response, 5 steps. Other models were unloaded before each model's runs.

**Inclusion rule (fixed in advance):**
1. the model fits in 16 GB RAM;
2. its overall strict success is at least 30 %.

From the models that pass, keep a spread of sizes and vendors, at most 5 models.

| Model | Vendor | Size | Strict a | Strict b | Strict c | Strict overall | Answer correct | Mean time (s) | Tok/s | Ollama RAM peak (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| lfm3:1.7b-q4_K_M | Liquid AI | 1.7B | 60 % | 100 % | 30 % | 63.3 % | 96.7 % | 6.6 | 17.4 | 1321 |
| llama3.2:3b | Meta | 3B | 10 % | 100 % | 0 % | 36.7 % | 86.7 % | 9.6 | 7.7 | 3216 |
| granite4.1:3b | IBM | 3B | 100 % | 100 % | 80 % | 93.3 % | 100 % | 10.0 | 6.6 | 2293 |
| phi4-mini:3.8b-q4_K_M | Microsoft | 3.8B | 100 % | 0 % | 0 % | 33.3 % | 46.7 % | 14.7 | 6.3 | 3201 |
| qwen3.5:4b-q4_K_M | Alibaba | 4B | 100 % | 100 % | 60 % | 86.7 % | 96.7 % | 21.6 | 3.9 | 4071 |
| granite4.1:8b | IBM | 8B | 60 % | 100 % | 90 % | 83.3 % | 100 % | 27.4 | 2.5 | 4958 |

- **All six pass the rule.**
- **phi4-mini was excluded:**
  - it made no executed tool call (it writes calls as JSON text, which Ollama 0.40.13
    does not parse);
  - its 33 % comes only from type a;
  - it has the lowest score.
- **Final set for experiment_2:** **lfm3:1.7b, granite4.1:3b, granite4.1:8b**, reduced
  from a proposed 5 by the author's decision. Reason for 3 instead of 5: unknown (not
  recorded).
- **Screening limitation:** raw background CPU before the runs averaged 57–81 % per
  model, so all screening runs are `valid = 0`. Their times and RAM values are
  indicative only.

---

## 6. experiment_1 (granite4.1:3b, `src/collect.py`)

**Grid:** 810 combinations = 30 tasks × `num_ctx` {1024, 2048, 4096} × `num_predict`
{128, 256, 512} × prompt length {short, medium, long}.
- Padding: 0 / 150 / 500 words of neutral text.
- Temperature 0.7, one request at a time.
- 10 passes. Each pass is blocked by `num_ctx`, shuffled inside the blocks, with a
  random block order.

**Result:**
- 810 / 810 valid, 27 cold starts.
- About 2.5 h (first to last row: 2 h 27 min).
- Mean corrected background CPU 9.0 %.

| Task type | Runs | Mean time (s) | Median time (s) | cpu_mean (%) | Strict | Answer correct | Mean steps |
|---|---|---|---|---|---|---|---|
| a_no_tool | 270 | 2.63 | 2.18 | 63.3 | 100 % | 100 % | 1.00 |
| b_one_tool | 270 | 6.30 | 5.93 | 69.7 | 89.3 % | 94.4 % | 1.90 |
| c_multi_tool | 270 | 15.67 | 15.38 | 72.1 | 71.5 % | 85.9 % | 2.82 |
| **all** | 810 | 8.20 | 6.07 | 68.4 | 86.9 % | 93.5 % | 1.91 |

**Overall means:** tokens/s 8.69; Ollama RAM peak 2500 MB; GPU memory peak 647 MB.

**EDA findings (`src/analyze.py`, figures 1–4):**
- Task type drives time and steps; type c is the slowest.
- `num_predict` has no effect: mean output is about 42–43 tokens and never reaches the
  limit. Mean time is 8.12 / 8.41 / 8.07 s for 128 / 256 / 512.
- `num_ctx` raises Ollama RAM (2369 / 2472 / 2660 MB for 1024 / 2048 / 4096). GPU memory
  changes only slightly (647 / 661 / 633 MB).
- `steps` and `tool_calls` are collinear (r = 1.00).
- `cpu_mean` = 0 in 8 very short runs (< 1.5 s), which were too short for enough
  samples.
- System RAM drifts upwards during a session: about 8.3 → 13.1 GB (lab notebook); the
  range of `ram_mean_mb` is 7179–13513 MB.

---

## 7. experiment_2 (`src/collect2.py`)

**Design:**
- **Models:** lfm3:1.7b-q4_K_M (`think=False`), granite4.1:3b, granite4.1:8b.
- **Factors:**
  - `concurrent_requests` {1, 2, 4}, sent at once, queued by Ollama's 1 slot;
  - `num_ctx` {512, 2048, 8192};
  - task type {a, b, c};
  - prompt length {short, medium, long}.
- **Fixed:** `num_predict` 512, temperature 0.7, 5 steps.
- **Grid per model:** 6 passes × 81 combinations = **486 groups, 1134 requests**, with
  the same groups, phrasings and order for every model.
- **Sessions:** one per model, one per night. All rows are in `experiment_2`; one row
  per request.
- **Group-level measures:** resource metrics are sampled for the whole group and copied
  to each request in it.
- **Cold start:** Ollama reported `load_duration` > 1 s for a request in the group.

### 7.1 Per-model summary (`results/exports/exp2_summary.csv`)

| Metric | lfm3:1.7b | granite4.1:3b | granite4.1:8b |
|---|---|---|---|
| Runs / valid | 1134 / 1134 | 1134 / 1134 | 1134 / 1134 |
| Mean total_time_s | 21.7 | 18.5 | 52.8 |
| Mean wait outside Ollama compute (est. queue), s | 12.2 | 10.5 | 30.3 |
| Tokens/s | 18.5 | 8.6 | 3.4 |
| Output tokens per request | 123.0 | 42.9 | 54.5 |
| System cpu_mean (%) | 72.0 | 70.7 | 70.5 |
| Ollama CPU mean (%) | 47.8 | 48.2 | 48.7 |
| Ollama RAM peak (MB) | 1380 | 2636 | 6165 |
| GPU memory peak (MB) | 642 (range 617–657) | 655 (633–667) | 650 (629–669) |
| Strict overall | 51.0 % | 82.9 % | 78.7 % |
| Strict a / b / c | 39.7 / 85.4 / 27.8 % | 100 / 76.5 / 72.2 % | 75.1 / 88.9 / 72.2 % |
| Cold-start groups | 18 | 18 | 18 |
| Mean corrected background CPU | 7.8 % | 8.9 % | 7.7 % |
| Session duration | 3 h 25 min | 2 h 53 min | 7 h 40 min |

- **Wait estimate:** `total_time_s` minus Ollama `load + prompt_eval + eval` durations.
  The queue is not measured directly.
- **Background CPU:** the corrected value ranged from 0.3 % to 14.9 % across the three
  sessions.
- **Missing values:** 3 granite4.1:8b rows have no GPU memory value (failed nvidia-smi
  read).

### 7.2 Functional-efficiency metrics (`results/exports/efficiency.csv`)

**Definitions:**
- strict/s = strict rate ÷ mean time;
- strict/GB = strict rate ÷ mean Ollama RAM peak in GB;
- tok/s per GB = tokens/s ÷ RAM in GB;
- strict per 1k = strict successes per 1000 output tokens.

| Model | Task | Strict | Time (s) | RAM (GB) | Strict/s | Strict/GB | Tok/s per GB | Strict per 1k out tokens |
|---|---|---|---|---|---|---|---|---|
| lfm3:1.7b | a | 0.397 | 13.6 | 1.35 | 0.029 | 0.294 | 14.0 | 5.3 |
| lfm3:1.7b | b | 0.854 | 15.6 | 1.35 | 0.055 | 0.634 | 13.9 | 10.4 |
| lfm3:1.7b | c | 0.278 | 36.0 | 1.35 | 0.008 | 0.206 | 13.3 | 1.3 |
| lfm3:1.7b | all | 0.510 | 21.7 | 1.35 | 0.023 | **0.378** | **13.7** | 4.1 |
| granite4.1:3b | a | 1.000 | 4.3 | 2.59 | 0.231 | 0.386 | 3.6 | 111.6 |
| granite4.1:3b | b | 0.765 | 13.9 | 2.57 | 0.055 | 0.297 | 3.4 | 27.6 |
| granite4.1:3b | c | 0.722 | 37.3 | 2.56 | 0.019 | 0.282 | 2.9 | 7.9 |
| granite4.1:3b | all | 0.829 | 18.5 | 2.57 | **0.045** | 0.322 | 3.3 | **19.3** |
| granite4.1:8b | a | 0.751 | 20.1 | 6.05 | 0.037 | 0.124 | 0.6 | 33.2 |
| granite4.1:8b | b | 0.889 | 46.9 | 6.03 | 0.019 | 0.148 | 0.6 | 20.1 |
| granite4.1:8b | c | 0.722 | 91.3 | 5.99 | 0.008 | 0.121 | 0.6 | 7.5 |
| granite4.1:8b | all | 0.787 | 52.8 | 6.02 | 0.015 | 0.131 | 0.6 | 14.4 |

### 7.3 Concurrency and num_ctx effects (`results/exports/exp2_effects.csv`)

Time per request = group wall time ÷ `concurrent_requests`.

| Model | Factor | Level | Mean time (s) | Wait (s) | Time per request (s) | Strict | Success | Prompt tokens per step |
|---|---|---|---|---|---|---|---|---|
| lfm3:1.7b | concurrency | 1 | 9.2 | 0.0 | 9.2 | 50.0 % | 88.3 % | 480 |
| lfm3:1.7b | concurrency | 2 | 15.5 | 5.8 | 9.4 | 50.0 % | 89.2 % | 479 |
| lfm3:1.7b | concurrency | 4 | 28.0 | 18.4 | 9.5 | 51.7 % | 89.8 % | 482 |
| granite4.1:3b | concurrency | 1 | 7.9 | 0.0 | 7.9 | 84.0 % | 85.8 % | 526 |
| granite4.1:3b | concurrency | 2 | 13.4 | 5.3 | 8.0 | 84.0 % | 86.1 % | 526 |
| granite4.1:3b | concurrency | 4 | 23.8 | 15.7 | 7.9 | 82.1 % | 86.3 % | 526 |
| granite4.1:8b | concurrency | 1 | 22.6 | 0.1 | 22.6 | 81.5 % | 90.1 % | 528 |
| granite4.1:8b | concurrency | 2 | 37.7 | 15.3 | 22.0 | 81.8 % | 90.4 % | 529 |
| granite4.1:8b | concurrency | 4 | 67.9 | 45.4 | 22.2 | 76.5 % | 90.3 % | 529 |
| lfm3:1.7b | num_ctx | 512 | 23.1 | 12.3 | 10.6 | 40.5 % | 71.2 % | 320 |
| lfm3:1.7b | num_ctx | 2048 | 20.5 | 11.8 | 8.7 | 57.7 % | 98.7 % | 561 |
| lfm3:1.7b | num_ctx | 8192 | 21.7 | 12.4 | 9.1 | 54.8 % | 98.4 % | 561 |
| granite4.1:3b | num_ctx | 512 | 15.1 | 8.1 | 6.8 | 62.4 % | 68.0 % | 348 |
| granite4.1:3b | num_ctx | 2048 | 20.0 | 11.5 | 8.4 | 93.1 % | 95.0 % | 615 |
| granite4.1:3b | num_ctx | 8192 | 20.6 | 11.8 | 8.6 | 93.1 % | 95.5 % | 616 |
| granite4.1:8b | num_ctx | 512 | 58.5 | 32.1 | 26.1 | 56.3 % | 70.9 % | 348 |
| granite4.1:8b | num_ctx | 2048 | 49.4 | 29.1 | 20.1 | 91.0 % | 100 % | 619 |
| granite4.1:8b | num_ctx | 8192 | 50.5 | 29.7 | 20.4 | 88.9 % | 100 % | 620 |

**Concurrency:**
- With 1 Ollama slot, time per request stays constant and the latency of each request
  grows with the queue.
- Strict success barely changes, except granite4.1:8b at 4 requests (81.8 → 76.5 %).

**Truncation at num_ctx 512:** Ollama truncates prompts to fit the context. Maximum
prompt tokens per step at 512:
- long prompts: exactly 258 for all models;
- medium prompts: 510 (granite) and 478 (lfm3).

At 2048 and 8192 the long prompts reach 1092–1107 tokens. Strict success at 512 is
30–35 points below 2048 for every model. 2048 and 8192 behave almost the same.

### 7.4 Drift check (`src/drift_check.py`, pass 1 vs pass 6)

The comparison uses identical group definitions (task_type, `num_ctx`,
`concurrent_requests`, prompt_length): 81 groups and 189 rows per pass.

| Model | total_time_s | tokens_per_s | cpu_mean |
|---|---|---|---|
| granite4.1:8b | 50.27 → 50.92 (+1.3 %) | 3.47 → 3.42 (−1.4 %) | 75.93 → 66.25 (−12.7 %) |
| granite4.1:3b | 17.76 → 18.95 (+6.7 %) | 9.04 → 8.18 (−9.5 %) | 77.69 → 67.43 (−13.2 %) |
| lfm3:1.7b | 20.20 → 22.48 (+11.3 %) | 18.38 → 18.53 (+0.8 %) | 77.84 → 69.31 (−11.0 %) |

**cpu_mean by pass 1–6:**
- granite3b: 77.7 / 72.1 / 70.3 / 68.9 / 67.9 / 67.4
- granite8b: 75.9 / 72.3 / 70.2 / 69.5 / 69.1 / 66.3
- lfm3: 77.8 / 73.2 / 71.1 / 71.1 / 69.2 / 69.3

**Interpretation:**
- **CPU:** the decline repeats in all three models along almost the same curve, although
  they ran at different times of day with the same schedule. The cause is unknown.
- **Generation speed:** it does not drop steadily, so there is no clear sign of thermal
  throttling.
- **Caveat:** task phrasings differ between passes.

---

## 8. Machine learning

### 8.1 experiment_1 (`src/train.py`, `results/exports/model_metrics.csv`)

- **Data:** n = 802; 8 runs with `cpu_mean` = 0 are excluded, as they are too short for
  CPU sampling.
- **Validation:** nested CV, 5 outer folds, grid search on 3 inner folds.
- **Targets:** total_time_s, cpu_mean.
- **Scenario A:** task_type, prompt_length, num_ctx, cold_start **+ prompt_tokens**.
  `prompt_tokens` sums over all agent steps, so it carries post-run information (leakage).
- **Scenario B:** task_type, prompt_length, num_ctx, cold_start (known before the run).

| Target | Model | A: MAE | A: RMSE | A: R² | B: MAE | B: RMSE | B: R² |
|---|---|---|---|---|---|---|---|
| total_time_s | LinearRegression | 1.56 ± 0.05 | 2.44 ± 0.56 | 0.85 ± 0.08 | 1.94 ± 0.09 | 3.13 ± 0.47 | 0.76 ± 0.09 |
| total_time_s | RandomForest | 1.08 ± 0.14 | 2.10 ± 0.66 | 0.89 ± 0.07 | 1.86 ± 0.09 | 2.99 ± 0.43 | 0.78 ± 0.07 |
| total_time_s | XGBoost | 1.08 ± 0.11 | 1.98 ± 0.65 | 0.90 ± 0.07 | 1.86 ± 0.05 | 2.99 ± 0.41 | 0.78 ± 0.07 |
| cpu_mean | LinearRegression | 5.39 ± 0.56 | 7.43 ± 1.03 | 0.17 ± 0.09 | 5.39 ± 0.56 | 7.45 ± 1.04 | 0.17 ± 0.10 |
| cpu_mean | RandomForest | 4.23 ± 0.48 | 5.97 ± 0.69 | 0.46 ± 0.08 | 5.47 ± 0.52 | 7.58 ± 0.93 | 0.13 ± 0.15 |
| cpu_mean | XGBoost | 4.08 ± 0.38 | 5.74 ± 0.55 | 0.50 ± 0.09 | 5.44 ± 0.53 | 7.54 ± 0.96 | 0.14 ± 0.14 |

Units: time in s, CPU in %.

**Permutation importance (scenario B, figure 7):**
- task_type dominates both targets: about 4.5 s MAE increase for time and about 0.8 for
  CPU.
- cold_start is second for CPU (about 0.43).
- prompt_length and num_ctx are near 0 for CPU.

### 8.2 experiment_2 (`src/train2.py`, `results/exports/model_metrics_exp2.csv`)

- **Data:** 3402 rows (gpu_mem_peak_mb: 3399).
- **Note on the source:** the tables in this section are scenarios B and B+ on all 3402
  rows, including num_ctx 512. The models shipped in the app are trained without
  num_ctx 512 (2268 rows, 972 groups); their R2 and MAE are in `models/metadata.json`
  (e.g. cpu_mean R² 0.16 ± 0.06).
- **Validation:** 5-fold CV **grouped by `group_key`**, with grid search on 3 grouped
  inner folds. Requests of one group share their resource measurements, so a group is
  never split between train and test.
- **Scenario B:** model (one-hot) + model_size_b (1.7 / 3 / 8), task_type,
  prompt_length, num_ctx, concurrent_requests, cold_start.
- **Scenario B+:** B + pass_number (diagnostic only).

| Scenario | Target | Model | MAE | RMSE | R² |
|---|---|---|---|---|---|
| B | total_time_s | LinearRegression | 13.64 ± 0.81 | 20.66 ± 2.34 | 0.61 ± 0.06 |
| B | total_time_s | **RandomForest** | 8.55 ± 0.79 | 14.96 ± 2.27 | **0.80 ± 0.05** |
| B | total_time_s | XGBoost | 8.65 ± 0.78 | 15.22 ± 2.44 | 0.79 ± 0.05 |
| B | cpu_mean | LinearRegression | 3.57 ± 0.29 | 5.49 ± 0.55 | 0.15 ± 0.06 |
| B | cpu_mean | RandomForest | 3.89 ± 0.30 | 5.77 ± 0.47 | 0.06 ± 0.11 |
| B | cpu_mean | **XGBoost** | 3.51 ± 0.25 | 5.38 ± 0.48 | **0.18 ± 0.06** |
| B | ollama_ram_peak_mb | LinearRegression | 208.4 ± 8.7 | 272.2 ± 10.8 | 0.98 ± 0.00 |
| B | ollama_ram_peak_mb | RandomForest | 159.3 ± 7.5 | 223.5 ± 11.2 | 0.99 ± 0.00 |
| B | ollama_ram_peak_mb | **XGBoost** | 145.2 ± 7.8 | 205.1 ± 11.5 | **0.99 ± 0.00** |
| B | gpu_mem_peak_mb | LinearRegression | 8.96 ± 0.42 | 11.17 ± 0.51 | 0.41 ± 0.05 |
| B | gpu_mem_peak_mb | RandomForest | 0.99 ± 0.17 | 2.08 ± 0.40 | 0.98 ± 0.01 |
| B | gpu_mem_peak_mb | **XGBoost** | 0.97 ± 0.18 | 1.82 ± 0.40 | **0.98 ± 0.01** |
| B+ | total_time_s | LinearRegression | 13.63 ± 0.81 | 20.66 ± 2.34 | 0.61 ± 0.06 |
| B+ | total_time_s | RandomForest | 8.31 ± 0.79 | 14.88 ± 2.31 | 0.80 ± 0.04 |
| B+ | total_time_s | XGBoost | 8.69 ± 0.74 | 15.16 ± 2.24 | 0.79 ± 0.04 |
| B+ | cpu_mean | LinearRegression | 2.90 ± 0.16 | 4.67 ± 0.66 | 0.39 ± 0.08 |
| B+ | cpu_mean | RandomForest | 2.60 ± 0.11 | 4.41 ± 0.56 | 0.46 ± 0.06 |
| B+ | cpu_mean | XGBoost | 2.42 ± 0.17 | 4.20 ± 0.64 | 0.51 ± 0.08 |
| B+ | ollama_ram_peak_mb | LinearRegression | 208.6 ± 6.9 | 270.9 ± 9.8 | 0.98 ± 0.00 |
| B+ | ollama_ram_peak_mb | RandomForest | 153.8 ± 7.9 | 215.4 ± 6.1 | 0.99 ± 0.00 |
| B+ | ollama_ram_peak_mb | XGBoost | 141.1 ± 5.3 | 197.6 ± 6.2 | 0.99 ± 0.00 |
| B+ | gpu_mem_peak_mb | LinearRegression | 8.96 ± 0.41 | 11.18 ± 0.51 | 0.41 ± 0.05 |
| B+ | gpu_mem_peak_mb | RandomForest | 0.58 ± 0.08 | 1.59 ± 0.32 | 0.99 ± 0.01 |
| B+ | gpu_mem_peak_mb | XGBoost | 0.69 ± 0.06 | 1.50 ± 0.32 | 0.99 ± 0.01 |

Units: time in s, CPU in %, RAM and GPU memory in MB.

- **B+ (pass_number):** raises cpu_mean R² from 0.18 to 0.51 (XGBoost), which confirms
  the drift within a session.
- **GPU memory:** its high R² reflects a very narrow range (617–669 MB), not a
  practically useful prediction.

### 8.3 Leave-one-model-out (LOMO)

- **Setup:** train on two models, test on the third. The model is described only by
  model_size_b (plus task_type, prompt_length, num_ctx, concurrent_requests, cold_start).
- **Parameters:** fixed, no search (RandomForest: max_depth 12, min_samples_leaf 5,
  300 trees; XGBoost: max_depth 6, learning rate 0.1, 300 trees).

| Target | Held-out model | Model | MAE | R² | Actual mean | Predicted mean |
|---|---|---|---|---|---|---|
| total_time_s | lfm3:1.7b | LinearRegression | 17.71 | −0.46 | 21.73 | 9.63 |
| total_time_s | lfm3:1.7b | RandomForest | 10.28 | 0.36 | 21.73 | 18.53 |
| total_time_s | lfm3:1.7b | XGBoost | 10.24 | 0.36 | 21.73 | 18.53 |
| total_time_s | granite4.1:3b | LinearRegression | 13.89 | 0.11 | 18.53 | 28.13 |
| total_time_s | granite4.1:3b | RandomForest | 9.40 | 0.54 | 18.53 | 21.74 |
| total_time_s | granite4.1:3b | XGBoost | 9.39 | 0.55 | 18.53 | 21.73 |
| total_time_s | granite4.1:8b | LinearRegression | 46.59 | −0.73 | 52.76 | 6.23 |
| total_time_s | granite4.1:8b | RandomForest | 34.28 | −0.20 | 52.76 | 18.54 |
| total_time_s | granite4.1:8b | XGBoost | 34.29 | −0.20 | 52.76 | 18.53 |
| ollama_ram_peak_mb | lfm3:1.7b | LinearRegression | 339.9 | −25.96 | 1380 | 1718 |
| ollama_ram_peak_mb | lfm3:1.7b | RandomForest | 1255.3 | −224.9 | 1380 | 2636 |
| ollama_ram_peak_mb | lfm3:1.7b | XGBoost | 1255.6 | −225.2 | 1380 | 2636 |
| ollama_ram_peak_mb | granite4.1:3b | LinearRegression | 273.8 | −0.45 | 2636 | 2368 |
| ollama_ram_peak_mb | granite4.1:3b | RandomForest | 1255.8 | −23.53 | 2636 | 1380 |
| ollama_ram_peak_mb | granite4.1:3b | XGBoost | 1255.6 | −23.52 | 2636 | 1380 |
| ollama_ram_peak_mb | granite4.1:8b | LinearRegression | 1300.3 | −5.70 | 6165 | 7465 |
| ollama_ram_peak_mb | granite4.1:8b | RandomForest | 3529.0 | −43.59 | 6165 | 2636 |
| ollama_ram_peak_mb | granite4.1:8b | XGBoost | 3529.1 | −43.59 | 6165 | 2636 |

**Conclusion:**
- Prediction does not generalise to an unseen model size.
- Tree models cannot extrapolate beyond the sizes they were trained on.
- Linear regression is closest for RAM but still errs by 274–1300 MB.
- The R² values per held-out model are very negative because within-model variance is
  small; MAE is the more meaningful metric here.

---

## 9. SHAP (`src/shap_exp2.py`, scenario B)

- **Model:** the best tree model per target, refit on all rows with its most common CV
  parameters.
- **Method:** TreeSHAP on a random sample of 800 rows. XGBoost values come from
  XGBoost's own TreeSHAP (`pred_contribs`), because shap 0.49.1 cannot read xgboost 3.x
  models.
- **Feature grouping:** one-hot columns are summed per feature; "model" = model one-hot
  columns + model_size_b.

| Target | Model (R²) | Top 1 | Top 2 | Top 3 |
|---|---|---|---|---|
| total_time_s | RandomForest (0.80) | task_type (15.9 s) | model (14.8 s) | concurrent_requests (10.3 s) |
| cpu_mean | XGBoost (0.18) | concurrent_requests (1.3 %) | task_type (0.93 %) | model (0.64 %) |
| ollama_ram_peak_mb | XGBoost (0.99) | model (1.9e3 MB) | num_ctx (206 MB) | task_type (14.5 MB) |
| gpu_mem_peak_mb | XGBoost (0.98) | num_ctx (8.97 MB) | model (5.84 MB) | cold_start (0.26 MB) |

The values in brackets are the mean |SHAP| in target units.

---

## 10. Figures (`results/figures/`)

| File | Caption |
|---|---|
| `1_boxplots_by_task_type.png` | experiment_1: time and resources by task type |
| `2_boxplots_by_num_ctx.png` | experiment_1: time and resources by context size |
| `3_scatter_prompt_tokens_vs_time.png` | experiment_1: prompt tokens vs total time |
| `4_correlation_heatmap.png` | experiment_1: correlation matrix of numeric variables |
| `5_predicted_vs_actual.png` | experiment_1, scenario A: predicted vs actual (out-of-fold) |
| `6_predicted_vs_actual_pre_run.png` | experiment_1, scenario B: predicted vs actual (out-of-fold) |
| `7_permutation_importance_pre_run.png` | experiment_1, scenario B: permutation importance by model |
| `8_drift_time_by_pass_experiment_2_granite8b.png` | experiment_2: mean request time by pass, granite4.1:8b |
| `8_drift_time_by_pass_experiment_2_granite3b.png` | experiment_2: mean request time by pass, granite4.1:3b |
| `8_drift_time_by_pass_experiment_2_lfm3.png` | experiment_2: mean request time by pass, lfm3:1.7b |
| `9_quality_vs_time.png` | experiment_2: strict success vs mean time per model and task type (bubble = Ollama RAM) |
| `10_strict_by_model_task.png` | experiment_2: strict success by model and task type |
| `11_resources_by_model.png` | experiment_2: system CPU, Ollama RAM peak and GPU memory peak by model |
| `12_concurrency_ctx_effects.png` | experiment_2: effect of concurrency and num_ctx on time and strict success |
| `13_exp2_predicted_vs_actual_B.png` | experiment_2, scenario B: predicted vs actual for 4 targets × 3 models |
| `14_shap_beeswarm_total_time_s.png` | SHAP summary, total_time_s (RandomForest) |
| `14_shap_beeswarm_cpu_mean.png` | SHAP summary, cpu_mean (XGBoost) |
| `14_shap_beeswarm_ollama_ram_peak_mb.png` | SHAP summary, ollama_ram_peak_mb (XGBoost) |
| `14_shap_beeswarm_gpu_mem_peak_mb.png` | SHAP summary, gpu_mem_peak_mb (XGBoost) |
| `15_shap_mean_abs_B.png` | Mean \|SHAP\| per feature for the 4 targets (scenario B) |

---

## 11. Limitations

- **One laptop:** the results apply to this hardware. Model weights stay mainly in
  system RAM; GPU memory stays at about 617–669 MB for every model and context size.
- **Simple tasks:** 30 tasks, 2 tools, 8 short documents. Harder tasks may behave
  differently.
- **Text-match answer check:** it can accept an answer that mentions the expected value
  in the wrong context.
- **Screening under load:** background CPU averaged 57–81 % raw, so all screening runs
  are `valid = 0` and their time and RAM values are indicative only. There was one run
  per task at temperature 0.
- **Context 512:** Ollama truncates long prompts, so results at 512 partly reflect a
  damaged prompt rather than the model.
- **Drift in CPU within a session:** about −11 to −13 % from pass 1 to pass 6 in all
  models; the cause is unknown. Task phrasings also differ between passes. An unlogged
  Ollama update is a possible factor, not a confirmed cause.
- **Short runs:** runs under about 1.5 s give too few CPU samples (cpu_mean = 0 in 8
  experiment_1 runs and 4 experiment_2 runs).
- **System RAM drift:** system RAM rises during long sessions, so it is not used as a
  feature.
- **Group-level resources:** in experiment_2, resource metrics are shared by all requests
  of a group; CV is grouped to avoid leakage.
- **Generalisation:** only 3 models and 3 sizes; prediction does not transfer to an
  unseen model size.
- **Ollama versions:** Ollama updates itself and the version was not logged per run.
  0.40.13 for experiment_1 and the screening, 0.40.15 for the experiment_2
  granite4.1:8b session, not recorded (Ollama auto-updates) for the granite4.1:3b and lfm3:1.7b
  sessions. phi4-mini's result partly reflects Ollama's tool-call parser.
- **Missing values:** 3 experiment_2 rows have no GPU memory value.
- **Unrecorded:** the reason for reducing the final set from 5 to 3 models.
