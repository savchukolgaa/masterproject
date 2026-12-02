# Thesis Context: Source of Truth

This file collects every fact needed to write the thesis text, ordered by the approved
3-chapter outline. Each section lists the facts to use, the exact numbers with their
source file, and the figures from `results/figures/` that belong there.

Sources: the database (`results/benchmark.db`), the exports (`results/exports/`), the logs
(`results/logs/`), the docs (`docs/`), the app snapshot
(`data_snapshots/experiment_2_snapshot.csv`) and the app models (`models/metadata.json`).
"unknown" means the number is not available. There are no calendar dates; the work is
ordered by stages.

**Two model sets: keep them apart in the text.**

| | Research models (Ch. 2) | App models (Ch. 3) |
|---|---|---|
| Script | `src/train2.py`, `src/shap_exp2.py` | `src/train_models.py` |
| Data | experiment_2, all 3402 rows, **including num_ctx 512** | snapshot without num_ctx 512: **2268 rows, 972 groups** |
| Metrics | `results/exports/model_metrics_exp2.csv` | `models/metadata.json` |
| total_time_s | RandomForest, R² 0.80 ± 0.05 | XGBoost, R² 0.88 ± 0.01 |
| SHAP | global: TreeSHAP on 800 sampled rows, mean \|SHAP\| (§2.5) | local: per prediction, XGBoost `pred_contribs` (§3.2.1) |

---

## 0. Topic, goal, object, subject, tasks, outline

**Official title:** *System for Predicting Hardware Resource Usage (CPU, RAM, GPU) by a Local SLM Agent Using Small Language Models.*

**Official title (Ukrainian):** «Система прогнозування використання апаратних ресурсів (CPU, RAM, GPU) засобами малих мовних моделей локальним SLM агентом».

**Supervisor's comments:**
- Small language models (SLMs) up to 8B parameters are acceptable.
- Very small models (under 1B) are not mandatory.
- The student chooses which resources to measure and predict.

**Goal:** measure how well small language models work as local tool-using agents and
how many hardware resources (CPU, RAM, GPU, time) they use; build machine-learning models
that predict this resource use from the run parameters, and deliver them as a prediction
system.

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
8. Develop a prediction system (prediction module, REST API, bilingual web interface,
   retraining, Docker) and state the validity limits of its predictions.

**Thesis outline:** Introduction; Ch. 1 Subject area (1.1–1.5); Ch. 2 Research of
resource usage by a local SLM agent (2.1–2.5); Ch. 3 Prediction system (3.1–3.4);
Conclusions.

---

# Chapter 1. Subject area

Chapter 1 is a review. Use the facts below as the concrete frame for the review; detailed
numbers of this study belong to Ch. 2 and Ch. 3 (forward references only).

**Figures from `results/figures/`:** none.

## 1.1 Hardware resources and local inference

**Facts to use:**
- Resources studied: system CPU, system RAM, CPU and RAM of the Ollama processes, GPU load,
  GPU memory, total response time (`src/monitor.py`).
- Typical consumer hardware of this study (CONTEXT §2.1.1): Intel Core i7-8565U, 16 GB
  RAM, NVIDIA GeForce GTX 1050 with Max-Q Design, **2 GB VRAM**.
- Local inference server: Ollama with **1 parallel slot** (default), so concurrent
  requests queue on the server.
- Models are 4-bit quantised (**Q4_K_M**).
- With 2 GB VRAM the weights stay mainly in system RAM. GPU memory peak, experiment_2:
  - **617–669 MB** = min–max of the per-run `gpu_mem_peak_mb` over **all 3399 runs** with
    a value (all models and context sizes);
  - per-model means: **642 / 655 / 650 MB** for 1.7B / 3B / 8B (per-model run ranges
    617–657 / 633–667 / 629–669 MB);
  - while the mean Ollama RAM peak grows with the model: **1380 / 2636 / 6165 MB**
    (`results/exports/exp2_summary.csv`; min–max checked on
    `data_snapshots/experiment_2_snapshot.csv`).
- Context size raises RAM: Ollama RAM peak **2369 / 2472 / 2660 MB** at num_ctx
  1024 / 2048 / 4096 (experiment_1, `src/analyze.py`).

## 1.2 Small language models and local deployment

**Facts to use:**
- Scope set by the supervisor: SLMs up to 8B; under 1B not mandatory.
- Candidate models (sizes and vendors, `docs/model_selection.md`, `model_screening`):

| Model | Vendor | Size |
|---|---|---|
| lfm3:1.7b-q4_K_M | Liquid AI | 1.7B |
| llama3.2:3b | Meta | 3B |
| granite4.1:3b | IBM | 3B |
| phi4-mini:3.8b-q4_K_M | Microsoft | 3.8B |
| qwen3.5:4b-q4_K_M | Alibaba | 4B |
| granite4.1:8b | IBM | 8B |
| qwen3:4b | Alibaba | 4B (excluded in selection) |

- Deployment issues seen in practice (illustrations for the review):
  - "thinking" modes: switched off with `think=False`; the Qwen-specific `/no_think` is
    added only for qwen models;
  - qwen3:4b leaks its reasoning into the answer on Ollama 0.40.13 even with thinking off;
  - phi4-mini writes tool calls as JSON text, which Ollama 0.40.13 does not parse, so it
    makes no executed tool call;
  - Ollama updates itself; versions seen: 0.40.13, 0.40.15, 0.40.16, 0.40.17.

## 1.3 Local SLM agent architecture and resource monitoring

**Facts to use (concepts; implementation numbers are in §2.1):**
- Agent loop: chat with tool calling; at each step the model either calls a tool or gives
  the final answer; the number of steps is capped (5 in this study).
- Tools: a calculator and a document search over local files.
- Task types by tool use: no tool, one tool, several tools in sequence.
- Success has two levels: the answer is correct; the answer is correct **and** the tools
  were used as intended (strict success).
- Monitoring: sampling in a background thread (psutil for CPU/RAM, nvidia-smi for GPU);
  system-level vs process-level metrics; mean and peak per run.
- Measurement problems to mention: background load (needs control), too short runs give too
  few samples, concurrent requests share one measurement window (group-level metrics).

## 1.4 Methods of resource usage prediction

**Facts to use:**
- Task type: tabular regression from run parameters known before the run.
- Algorithms used: linear regression, Random Forest, XGBoost.
- Validation: nested cross-validation (outer folds for the score, inner folds for the grid
  search); grouped CV when rows share measurements (`group_key`).
- Leakage: a feature that is only known after the run (e.g. `prompt_tokens` summed over
  all steps) inflates the score; therefore pre-run scenario B.
- Metrics: MAE, RMSE, R².
- Interpretation: permutation importance; SHAP, TreeSHAP for tree models; XGBoost's own
  TreeSHAP (`pred_contribs`).
- Generalisation check: leave-one-model-out (LOMO); tree models cannot extrapolate.
- Library versions: scikit-learn 1.7.2, xgboost 3.2.0, shap 0.49.1.

## 1.5 Problem statement

**Facts to use:**
- Goal, object, subject and tasks from §0.
- Gap to state: little published data on the resource use of **local tool-using SLM agents**
  on consumer hardware, and no simple tool that predicts it before a run.
- What the work must deliver: a measurement setup, a dataset, factor analysis,
  efficiency comparison, prediction models with honest validation, and a usable prediction
  system with stated validity limits.

---

# Chapter 2. Research of resource usage by a local SLM agent

## 2.1 Environment and agent

### 2.1.1 Hardware and software

**Figures:** none.

| Component | Value |
|---|---|
| CPU | Intel Core i7-8565U |
| RAM | 16 GB |
| GPU | NVIDIA GeForce GTX 1050 with Max-Q Design, 2 GB VRAM (driver 582.78 at the time of writing; driver during the experiments: unknown) |
| OS | Windows 11 Home Single Language 10.0.26200 |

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

### 2.1.2 Agent and success metrics (`src/agent.py`)

**Figures:** none.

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
  The experiments vary these (§2.2).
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

### 2.1.3 Monitoring and background load control

**Figures:** none.

- **Monitoring (`src/monitor.py`):** psutil + nvidia-smi every **0.5 s** in a background
  thread. It records the mean and peak of:
  - system CPU and RAM;
  - CPU and RAM of the Ollama processes;
  - GPU load and GPU memory.
- **Background-load control:**
  - Before each run or group, the collector waits up to **30 s** for the corrected
    background CPU to fall below **15 %**.
  - Corrected background CPU = system CPU minus Ollama, the project's Python processes
    and Claude Code.
  - `valid = 1` when it is below 15 %.
- **Achieved background:** mean corrected background CPU 9.0 % (experiment_1);
  7.8 / 8.9 / 7.7 % for lfm3 / granite3b / granite8b in experiment_2, range 0.3–14.9 %
  (`results/exports/exp2_summary.csv`).
- **Short runs:** runs under about 1.5 s give too few CPU samples: `cpu_mean` = 0 in
  8 experiment_1 runs and 4 experiment_2 runs.
- **Missing values:** 3 granite4.1:8b rows have no GPU memory value (failed nvidia-smi
  read).

**Storage: SQLite (`results/benchmark.db`).** Why SQLite:
- a single file, no server needed, built into Python;
- every run is committed at once, so collection can resume after an interruption;
- easy SQL queries and CSV/Excel export.

**`experiments`:** `experiment_id`, `name` (unique), `created_at`, `description`,
`started_at`, `finished_at`, `notes` (one summary line per collection session).

**`runs`:** one row per run or request. Main column groups:
- **Identification:** `run_id`, `experiment_id`, `timestamp`, `model`, `session_id`;
  `combo_key` (grid combination, used to resume); `pass_number`, `block_order`.
- **Factors:** `task_type`, `prompt_length`, `padding_words`, `num_ctx`,
  `num_ctx_effective`; `num_predict`, `temperature`, `concurrent_requests`,
  `prompt_variant`, `think`.
- **experiment_2 groups:** `group_key`, `request_index`, `start_offset_s`, `group_wall_s`.
- **Agent outcome:** `steps`, `tool_calls`, `success`, `success_strict`, `task_text`,
  `final_answer`, `tool_call_args` (JSON).
- **Tokens and timing:** `prompt_tokens`, `output_tokens`, `tokens_per_s`,
  `total_time_s`; Ollama's own `load_duration_s`, `prompt_eval_duration_s`,
  `eval_duration_s`; `cold_start`.
- **Resources (mean / peak):**
  - system: `cpu_mean` / `cpu_peak`, `ram_mean_mb` / `ram_peak_mb`;
  - GPU: `gpu_mean` / `gpu_peak`, `gpu_mem_mean_mb` / `gpu_mem_peak_mb`;
  - Ollama processes: `ollama_cpu_mean` / `ollama_cpu_peak`, `ollama_ram_mean_mb` /
    `ollama_ram_peak_mb`;
  - at group start: `system_ram_start_mb`, `ollama_ram_start_mb`.
- **Background:** `background_cpu_percent`, `background_cpu_corrected`,
  `background_ram_free_mb`, `valid`.

## 2.2 Model choice and experiment planning

**Figures:** none.

### Rows per experiment (runs / valid), `results/benchmark.db`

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

### First selection: one model for experiment_1 (`docs/model_selection.md`)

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
- **Decision:** granite4.1:3b.

### Screening for experiment_2 (`model_screening`)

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
- **phi4-mini was excluded:** it made no executed tool call (it writes calls as JSON text,
  which Ollama 0.40.13 does not parse); its 33 % comes only from type a; it has the lowest
  score.
- **Final set for experiment_2:** **lfm3:1.7b, granite4.1:3b, granite4.1:8b**, reduced
  from a proposed 5 by the author's decision. The set keeps the 1.7B–8B size range (the
  smallest and the largest allowed size), the granite4.1:3b vs granite4.1:8b same-family
  comparison, two vendors (Liquid AI, IBM) and a spread of tool-use quality (63 / 83 / 93 %
  strict) (`docs/lab_notebook.md` stage 8, `docs/model_selection.md`).
- **Screening limitation:** raw background CPU before the runs averaged 57–81 % per
  model, so all screening runs are `valid = 0`. Their times and RAM values are indicative
  only. One run per task at temperature 0.

### experiment_1 plan (granite4.1:3b, `src/collect.py`)

**Grid:** 810 combinations = 30 tasks × `num_ctx` {1024, 2048, 4096} × `num_predict`
{128, 256, 512} × prompt length {short, medium, long}.
- Padding: 0 / 150 / 500 words of neutral text.
- Temperature 0.7, one request at a time.
- 10 passes. Each pass is blocked by `num_ctx`, shuffled inside the blocks, with a random
  block order.

**Execution:** 810 / 810 valid, 27 cold starts; about 2.5 h (first to last row: 2 h
27 min); mean corrected background CPU 9.0 %.

### experiment_2 plan (`src/collect2.py`)

- **Models:** lfm3:1.7b-q4_K_M (`think=False`), granite4.1:3b, granite4.1:8b.
- **Factors:**
  - `concurrent_requests` {1, 2, 4}, sent at once, queued by Ollama's 1 slot;
  - `num_ctx` {512, 2048, 8192};
  - task type {a, b, c};
  - prompt length {short, medium, long}.
- **Fixed:** `num_predict` 512, temperature 0.7, 5 steps.
- **Grid per model:** 6 passes × 81 combinations = **486 groups, 1134 requests**, with
  the same groups, phrasings and order for every model.
- **Sessions:** one per model, one per night. All rows are in `experiment_2`; one row per
  request. Session duration: 3 h 25 min (lfm3), 2 h 53 min (granite3b), 7 h 40 min
  (granite8b).
- **Group-level measures:** resource metrics are sampled for the whole group and copied to
  each request in it.
- **Cold start:** Ollama reported `load_duration` > 1 s for a request in the group;
  18 cold-start groups per model.

## 2.3 Influence of parameters

### 2.3.1 Task type, context size, concurrency

**Figures:**
- `1_boxplots_by_task_type.png` (experiment_1, task type);
- `2_boxplots_by_num_ctx.png` (experiment_1, context size);
- `3_scatter_prompt_tokens_vs_time.png` (experiment_1, prompt tokens vs time);
- `4_correlation_heatmap.png` (experiment_1, correlations);
- `12_concurrency_ctx_effects.png` (experiment_2, concurrency and num_ctx);
- `8_drift_time_by_pass_experiment_2_granite3b.png`,
  `8_drift_time_by_pass_experiment_2_granite8b.png`,
  `8_drift_time_by_pass_experiment_2_lfm3.png` (drift within a session).

**Task type, experiment_1 (granite4.1:3b, `src/analyze.py`):**

| Task type | Runs | Mean time (s) | Median time (s) | cpu_mean (%) | Strict | Answer correct | Mean steps |
|---|---|---|---|---|---|---|---|
| a_no_tool | 270 | 2.63 | 2.18 | 63.3 | 100 % | 100 % | 1.00 |
| b_one_tool | 270 | 6.30 | 5.93 | 69.7 | 89.3 % | 94.4 % | 1.90 |
| c_multi_tool | 270 | 15.67 | 15.38 | 72.1 | 71.5 % | 85.9 % | 2.82 |
| **all** | 810 | 8.20 | 6.07 | 68.4 | 86.9 % | 93.5 % | 1.91 |

Overall means: tokens/s 8.69; Ollama RAM peak 2500 MB; GPU memory peak 647 MB.

**EDA findings, experiment_1:**
- Task type drives time and steps; type c is the slowest.
- `num_predict` has no effect: mean output is about 42–43 tokens and never reaches the
  limit. Mean time is 8.12 / 8.41 / 8.07 s for 128 / 256 / 512.
- `num_ctx` raises Ollama RAM (2369 / 2472 / 2660 MB for 1024 / 2048 / 4096). GPU memory
  changes only slightly (647 / 661 / 633 MB).
- `steps` and `tool_calls` are collinear (r = 1.00).
- `cpu_mean` = 0 in 8 very short runs (< 1.5 s).
- System RAM drifts upwards during a session: about 8.3 → 13.1 GB (lab notebook); the
  range of `ram_mean_mb` is 7179–13513 MB. Hence system RAM is not used as a feature.

**Concurrency and num_ctx, experiment_2 (`results/exports/exp2_effects.csv`).**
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

- **Wait estimate:** `total_time_s` minus Ollama `load + prompt_eval + eval` durations.
  The queue is not measured directly.
- **Concurrency:** with 1 Ollama slot, time per request stays constant and the latency of
  each request grows with the queue. Strict success barely changes, except granite4.1:8b
  at 4 requests (81.8 → 76.5 %).
- **Truncation at num_ctx 512:** Ollama truncates prompts to fit the context. Maximum
  prompt tokens per step at 512: long prompts exactly 258 for all models; medium prompts
  510 (granite) and 478 (lfm3). At 2048 and 8192 the long prompts reach 1092–1107 tokens.
  Strict success at 512 is 30–35 points below 2048 for every model; 2048 and 8192 behave
  almost the same. **This is why the app models exclude num_ctx 512 (Ch. 3).**

**Drift within a session (`src/drift_check.py`, pass 1 vs pass 6).** Identical group
definitions (task_type, `num_ctx`, `concurrent_requests`, prompt_length): 81 groups and
189 rows per pass.

| Model | total_time_s | tokens_per_s | cpu_mean |
|---|---|---|---|
| granite4.1:8b | 50.27 → 50.92 (+1.3 %) | 3.47 → 3.42 (−1.4 %) | 75.93 → 66.25 (−12.7 %) |
| granite4.1:3b | 17.76 → 18.95 (+6.7 %) | 9.04 → 8.18 (−9.5 %) | 77.69 → 67.43 (−13.2 %) |
| lfm3:1.7b | 20.20 → 22.48 (+11.3 %) | 18.38 → 18.53 (+0.8 %) | 77.84 → 69.31 (−11.0 %) |

cpu_mean by pass 1–6:
- granite3b: 77.7 / 72.1 / 70.3 / 68.9 / 67.9 / 67.4
- granite8b: 75.9 / 72.3 / 70.2 / 69.5 / 69.1 / 66.3
- lfm3: 77.8 / 73.2 / 71.1 / 71.1 / 69.2 / 69.3

Interpretation: the CPU decline repeats in all three models along almost the same curve,
although they ran at different times of day with the same schedule; the cause is unknown.
Generation speed does not drop steadily, so there is no clear sign of thermal throttling.
Caveat: task phrasings differ between passes. An unlogged Ollama update is a possible
factor, not a confirmed cause.

### 2.3.2 Model size

**Figures:**
- `9_quality_vs_time.png` (strict success vs time, bubble = Ollama RAM);
- `10_strict_by_model_task.png` (strict success by model and task type);
- `11_resources_by_model.png` (system CPU, Ollama RAM peak, GPU memory peak by model).

**Per-model summary, experiment_2 (`results/exports/exp2_summary.csv`):**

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

**Functional-efficiency metrics (`results/exports/efficiency.csv`).** Definitions:
strict/s = strict rate ÷ mean time; strict/GB = strict rate ÷ mean Ollama RAM peak in GB;
tok/s per GB = tokens/s ÷ RAM in GB; strict per 1k = strict successes per 1000 output
tokens.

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

**Key points:** RAM grows with size (1380 → 2636 → 6165 MB); GPU memory does not
(617–669 MB); system CPU is about the same for all sizes (70.5–72.0 %); the 8B model is
2.9× slower than the 3B with lower strict success; granite4.1:3b is best by strict/s and
strict per 1k tokens, lfm3 by strict/GB and tok/s per GB.

## 2.4 Prediction models and validation

### 2.4.1 Features, scenarios, method

**Figures:** none.

**experiment_1 (`src/train.py`):**
- Data: n = 802; 8 runs with `cpu_mean` = 0 excluded (too short for CPU sampling).
- Validation: nested CV, 5 outer folds, grid search on 3 inner folds.
- Targets: total_time_s, cpu_mean.
- **Scenario A:** task_type, prompt_length, num_ctx, cold_start **+ prompt_tokens**.
  `prompt_tokens` sums over all agent steps, so it carries post-run information (leakage).
- **Scenario B:** task_type, prompt_length, num_ctx, cold_start (known before the run).

**experiment_2 (`src/train2.py`):**
- Data: 3402 rows (gpu_mem_peak_mb: 3399), **including num_ctx 512**.
- Validation: 5-fold CV **grouped by `group_key`**, with grid search on 3 grouped inner
  folds. Requests of one group share their resource measurements, so a group is never
  split between train and test.
- Targets: total_time_s, cpu_mean, ollama_ram_peak_mb, gpu_mem_peak_mb.
- **Scenario B:** model (one-hot) + model_size_b (1.7 / 3 / 8), task_type, prompt_length,
  num_ctx, concurrent_requests, cold_start.
- **Scenario B+:** B + pass_number (diagnostic only).

**Leave-one-model-out (LOMO):** train on two models, test on the third. The model is
described only by model_size_b (plus task_type, prompt_length, num_ctx,
concurrent_requests, cold_start). Fixed parameters, no search (RandomForest: max_depth 12,
min_samples_leaf 5, 300 trees; XGBoost: max_depth 6, learning rate 0.1, 300 trees).

### 2.4.2 Results

**Figures:**
- `5_predicted_vs_actual.png` (experiment_1, scenario A, out-of-fold);
- `6_predicted_vs_actual_pre_run.png` (experiment_1, scenario B, out-of-fold);
- `7_permutation_importance_pre_run.png` (experiment_1, scenario B, permutation importance);
- `13_exp2_predicted_vs_actual_B.png` (experiment_2, scenario B, 4 targets × 3 models).

**experiment_1 (`results/exports/model_metrics.csv`):**

| Target | Model | A: MAE | A: RMSE | A: R² | B: MAE | B: RMSE | B: R² |
|---|---|---|---|---|---|---|---|
| total_time_s | LinearRegression | 1.56 ± 0.05 | 2.44 ± 0.56 | 0.85 ± 0.08 | 1.94 ± 0.09 | 3.13 ± 0.47 | 0.76 ± 0.09 |
| total_time_s | RandomForest | 1.08 ± 0.14 | 2.10 ± 0.66 | 0.89 ± 0.07 | 1.86 ± 0.09 | 2.99 ± 0.43 | 0.78 ± 0.07 |
| total_time_s | XGBoost | 1.08 ± 0.11 | 1.98 ± 0.65 | 0.90 ± 0.07 | 1.86 ± 0.05 | 2.99 ± 0.41 | 0.78 ± 0.07 |
| cpu_mean | LinearRegression | 5.39 ± 0.56 | 7.43 ± 1.03 | 0.17 ± 0.09 | 5.39 ± 0.56 | 7.45 ± 1.04 | 0.17 ± 0.10 |
| cpu_mean | RandomForest | 4.23 ± 0.48 | 5.97 ± 0.69 | 0.46 ± 0.08 | 5.47 ± 0.52 | 7.58 ± 0.93 | 0.13 ± 0.15 |
| cpu_mean | XGBoost | 4.08 ± 0.38 | 5.74 ± 0.55 | 0.50 ± 0.09 | 5.44 ± 0.53 | 7.54 ± 0.96 | 0.14 ± 0.14 |

Units: time in s, CPU in %.

Permutation importance (scenario B, figure 7): task_type dominates both targets (about
4.5 s MAE increase for time, about 0.8 for CPU); cold_start is second for CPU (about
0.43); prompt_length and num_ctx are near 0 for CPU.

**experiment_2, research models (`results/exports/model_metrics_exp2.csv`, all 3402 rows
including num_ctx 512):**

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
  the drift within a session (§2.3.1).
- **GPU memory:** its high R² reflects a very narrow range (617–669 MB), not a practically
  useful prediction.
- **Note:** the app models of Ch. 3 are retrained without num_ctx 512; their metrics are
  in §3.4, not here.

**LOMO results:**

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

LOMO conclusion: prediction does not generalise to an unseen model size; tree models
cannot extrapolate beyond the sizes they were trained on; linear regression is closest for
RAM but still errs by 274–1300 MB; the R² values per held-out model are very negative
because within-model variance is small, so MAE is the more meaningful metric.

## 2.5 Interpretation (SHAP) — research models

**Figures:**
- `14_shap_beeswarm_total_time_s.png` (RandomForest);
- `14_shap_beeswarm_cpu_mean.png` (XGBoost);
- `14_shap_beeswarm_ollama_ram_peak_mb.png` (XGBoost);
- `14_shap_beeswarm_gpu_mem_peak_mb.png` (XGBoost);
- `15_shap_mean_abs_B.png` (mean |SHAP| per feature, 4 targets).

**Which model:** the **research** models of §2.4.2 (`src/shap_exp2.py`, scenario B,
**all 3402 rows, including num_ctx 512**). The best tree model per target is refit on all
rows with its most common CV parameters. Not the app models (see §3.2.1).

- **Method:** global TreeSHAP on a random sample of **800 rows**. XGBoost values come from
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

The values in brackets are the mean |SHAP| in target units. Because num_ctx 512 is in this
data, the num_ctx contribution partly reflects prompt truncation at 512.

---

# Chapter 3. Prediction system

**Figures from `results/figures/`:** none in this chapter. Use the app screenshots in
`docs/images/` (`calculator.png`, `calculator_en.png`, `compare.png`, `recommend.png`,
`about.png`) and the architecture diagram from `docs/design.md` §3.

## 3.1 Requirements and architecture (`docs/design.md`)

**Figures:** architecture diagram (mermaid, `docs/design.md` §3); screenshot
`docs/images/about.png`.

**Users:** an engineer or company planning to run a local agent on its own hardware; the
thesis author (reproducing and extending measurements).

**Functional requirements:**
- F1. Predict time, Ollama RAM peak, GPU memory peak and strict-success estimate for a
  chosen configuration (model, task type, prompt length, num_ctx, concurrency, cold start).
- F2. Explain each prediction with SHAP (top contributing features).
- F3. Compare models by quality, time, RAM and efficiency.
- F4. Recommend models for constraints (max RAM, max time, min strict success).
- F5. Show model quality and validity limits next to every result.
- F6. Retrain the prediction models from a measurement dataset (new data, new hardware).
- F7. UI in Ukrainian and English.

**Non-functional:** runs locally, no external services; reproducible with Docker; no raw
database or long texts in the repository, only aggregated snapshots; predictions always
labelled with error band and validity range.

**Out of scope:** running new Ollama measurements from the web UI, user accounts, cloud
deployment, prediction for models outside the training set.

**Layers:** (1) measurement: agent, monitor, collection scripts, SQLite; (2) data:
aggregated snapshot CSV; (3) training: script that reads a snapshot and writes models plus
metadata; (4) prediction core: `predictor` module, pure functions, no web code; (5) API:
FastAPI; (6) web page: static HTML + JavaScript served by FastAPI, talks to the API only.
Key rule: the web page and the API contain no model logic.

**Technology choices:**

| Concern | Choice | Alternatives | Reason |
|---|---|---|---|
| API | FastAPI + Uvicorn | Flask | typed schemas, automatic docs (/docs) |
| Web page | static HTML + vanilla JS + Chart.js | Streamlit, React | no build step, one container, small |
| i18n | JSON dictionaries (uk.json, en.json), language switch | gettext | simple |
| ML | scikit-learn, XGBoost | LightGBM | already used in the study |
| Explanations | XGBoost native TreeSHAP (pred_contribs) | shap library | shap cannot read xgboost 3.x models |
| Model store | joblib + metadata JSON | ONNX | enough for this size |
| Validation | pydantic models in FastAPI | manual | input range checks |
| Tests | pytest + FastAPI TestClient | none | cheap safety net |
| Packaging | Dockerfile + docker compose | venv only | reproducible demo |

App runtime versions (`requirements-app.txt`): fastapi 0.162.5, pydantic 2.14.2,
uvicorn 0.54.0, python-multipart 0.0.32, joblib 1.6.0, xgboost-cpu 3.2.0, scikit-learn
1.7.2, pandas 2.3.3, numpy 2.2.6.

## 3.2 Implementation

### 3.2.1 Prediction module and REST API

**Figures:** none.

**Data and training (`src/build_snapshot.py`, `src/train_models.py`, `models/`):**
- Snapshot `data_snapshots/experiment_2_snapshot.csv`: 3402 rows, 1458 groups, long text
  columns removed.
- App training excludes **num_ctx 512** (prompt truncation, §2.3.1): **2268 rows,
  972 groups**.
- Features: scenario B (categorical: model, task_type, prompt_length; numeric:
  model_size_b, num_ctx, concurrent_requests, cold_start).
- Validation: nested grouped CV by `group_key`, 5 outer / 3 inner folds; grids
  RandomForest (300 trees, max_depth {None, 12}, min_samples_leaf {1, 5}) and XGBoost
  (300 trees, max_depth {3, 6}, learning rate {0.05, 0.1}); selection by max mean R².
- Store: one joblib per target + `models/metadata.json` (snapshot SHA-256, features,
  training ranges, CV metrics, candidates, versions, seed 42).
- Selected algorithm: **XGBoost for all four targets** (metrics in §3.4).

**Prediction module (`src/predictor/`):** `store.py` (load models, metadata, success
table), `validation.py` (input checks against training ranges), `predict.py`,
`explain.py`, `compare.py`.
- **Error band:** predicted value ± CV MAE of that target (lower bound clipped at 0).
- **cpu_mean:** `range_only` — no point value, only a band, with a warning (R² 0.16).
- **Warnings:** `range_only`, `near_constant` (GPU memory), `no_success_data`,
  `few_runs` (fewer than 30 measured runs), `no_explanation`.
- **Strict-success estimate:** measured rate per (model, task_type) from the snapshot
  rows used for training (num_ctx ≠ 512), 252 runs each
  (`data_snapshots/experiment_2_snapshot.csv`, computed):

| Model | a_no_tool | b_one_tool | c_multi_tool | all |
|---|---|---|---|---|
| lfm3:1.7b | 32.1 % | 96.8 % | 39.7 % | 56.2 % |
| granite4.1:3b | 100 % | 84.1 % | 95.2 % | 93.1 % |
| granite4.1:8b | 74.6 % | 100 % | 95.2 % | 89.9 % |

**How the computed numbers are reproduced** (strict success without num_ctx 512 and the
median times below; same filter as `success_table` in `src/predictor/store.py`), from the
repository root:

```bash
venv/Scripts/python -c "
import pandas as pd
d = pd.read_csv('data_snapshots/experiment_2_snapshot.csv')
r = d[d.num_ctx != 512]
print(r.groupby(['model', 'task_type']).success_strict.agg(['mean', 'count']).round(3))
print(r.groupby('model').success_strict.mean().round(3))
print(r.groupby('model').total_time_s.median().round(1))
"
```

- **SHAP in the app (local, app models, without num_ctx 512):** per prediction, XGBoost
  `pred_contribs` on the app model; one-hot contributions summed per feature, sorted by
  |contribution|; contributions + base value = prediction (tested). Do not mix with the
  global research SHAP of §2.5.
- **Comparison and recommendation (`compare.py`):** per-model table from the snapshot;
  `/recommend` filters by max RAM, max time, min strict success and ranks by
  **success per second = strict rate ÷ median time**. Median time without num_ctx 512:
  15.7 s (lfm3), 13.2 s (granite3b), 42.1 s (granite8b).

**REST API (`app/main.py`, `app/compare_routes.py`, `app/schemas.py`):**

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness (also used by the Docker healthcheck) |
| `GET /meta` | models, training ranges, metrics, versions |
| `POST /predict` | predictions, error bands, SHAP contributions, strict success, warnings |
| `GET /compare` | per-model table from the snapshot |
| `POST /recommend` | models meeting constraints, ranked by success per second |
| `POST /retrain` | retrain from the snapshot or an uploaded CSV (§3.3) |
| `GET /` | web page |

Invalid input returns HTTP 422 with a message per field.

### 3.2.2 Web interface

**Figures:** `docs/images/calculator.png`, `docs/images/calculator_en.png`,
`docs/images/compare.png`, `docs/images/recommend.png`, `docs/images/about.png`.

- Static page `app/static/index.html`, vanilla JS (`api.js`, `app.js`, `calculator.js`,
  `compare.js`, `i18n.js`), Chart.js bundled in `app/static/vendor/` (no CDN, works
  offline).
- Sections: Calculator, Comparison, Recommendation, Retraining, About.
- Language switch uk/en in the header; dictionaries `app/static/i18n/uk.json`, `en.json`.
- Calculator shows each value with its error band, R² and MAE, the SHAP chart, the
  strict-success estimate and warnings. The form offers only values inside the training
  ranges: the measured values plus, for `num_ctx`, unmeasured powers of two between them
  (e.g. 4096), labelled as interpolated; `num_ctx` 512 is never offered
  (`app/static/js/calculator.js`). The API rejects out-of-range input with 422 and accepts
  unmeasured in-range values with an `interpolated` warning
  (`src/predictor/validation.py`).
- The page calls the API only; it has no model logic.

## 3.3 Retraining and Docker

**Figures:** none.

**Retraining (`src/retrain.py`, `POST /retrain`):**
- Source: the committed snapshot or an uploaded CSV with the same schema.
- Upload limit **20 MB**; at least **50 distinct `group_key`** after the num_ctx 512
  exclusion (nested grouped CV needs them).
- Schema checks: missing/unexpected columns, empty values, unknown category values,
  integer and 0/1 columns, positive and finite numeric targets.
- Safe swap: train into a staging directory → smoke check (load and predict) → back up the
  current models to `results/backups/` → swap in; restore from backup on failure.
- Returns the new CV metrics per target.

**Docker (`Dockerfile`, `compose.yaml`):**
- One container: `python:3.10-slim`, FastAPI app + static page + trained models; no Ollama,
  no database.
- CPU-only xgboost wheel (smaller image); `libgomp1` for OpenMP.
- Non-root user `appuser`; port 8000; healthcheck `curl /health` every 30 s.
- Compose: service `app`, named volume `models` so retrained models survive restarts;
  `docker compose down -v` resets to the committed models.

## 3.4 Testing and validity of predictions

**Figures:** none (optionally `13_exp2_predicted_vs_actual_B.png` as a reminder of the
research fit, labelled as research models).

**Testing:** pytest + FastAPI TestClient, 15 test files in `tests/` (predictor, explain,
compare, API, retrain, web, about, docker, layout, repo, training, baseline and coverage):
**150 passed, 1 warning** (fresh run of `venv/Scripts/python -m pytest -q` from the
repository root: `main` at commit f92881d gave 146; +4 tests in
`tests/test_baseline_coverage.py` from issue #43, not merged yet). Cover normal and out-of-range inputs, 422 errors, SHAP additivity,
valid and invalid uploads, backup restore.

**App model metrics (`models/metadata.json`, nested grouped CV, 2268 rows without
num_ctx 512):**

| Target | Algorithm | Params | MAE | RMSE | R² | LinearRegression R² | RandomForest R² |
|---|---|---|---|---|---|---|---|
| total_time_s | XGBoost | lr 0.1, depth 3, 300 trees | 6.78 ± 0.19 s | 10.12 ± 0.40 | **0.88 ± 0.01** | 0.72 | 0.87 |
| ollama_ram_peak_mb | XGBoost | lr 0.05, depth 3, 300 trees | 135.4 ± 13.8 MB | 186.0 ± 17.7 | **0.99 ± 0.00** | 0.98 | 0.99 |
| gpu_mem_peak_mb | XGBoost | lr 0.05, depth 3, 300 trees | 1.01 ± 0.12 MB | 2.01 ± 0.23 | 0.98 ± 0.00 | 0.87 | 0.98 |
| cpu_mean | XGBoost (range only) | lr 0.05, depth 3, 300 trees | 3.67 ± 0.16 % | 5.73 ± 0.68 | 0.16 ± 0.06 | 0.15 | 0.08 |

Compared with the research models (§2.4.2): removing num_ctx 512 raises total_time_s R²
from 0.80 to 0.88 and lowers MAE from 8.55 to 6.78 s.

**Baseline and band coverage (`src/baseline_coverage.py`, `results/exports/baseline_coverage.csv`, issue #43).**
Same 2268 rows and nested grouped CV; the XGBoost metrics match `models/metadata.json`.
Baseline = training-fold mean per (model, task_type). Coverage = share of out-of-fold actual
values inside prediction ± CV MAE (lower bound ≥ 0), as in `src/predictor/predict.py`.

| Target | Baseline MAE | Baseline R² | XGBoost MAE | XGBoost R² | MAE reduction | Coverage ± MAE | 80 % half-width | 90 % half-width |
|---|---|---|---|---|---|---|---|---|
| total_time_s | 12.35 ± 0.47 s | 0.65 ± 0.05 | 6.78 s | 0.88 | 45 % | 65.4 % | 10.8 s | 16.7 s |
| ollama_ram_peak_mb | 266.2 ± 17.9 MB | 0.97 ± 0.00 | 135.4 MB | 0.99 | 49 % | 65.2 % | 213.8 MB | 319.0 MB |
| gpu_mem_peak_mb | 9.81 ± 0.54 MB | 0.52 ± 0.05 | 1.01 MB | 0.98 | 90 % | 71.7 % | 1.67 MB | 2.66 MB |
| cpu_mean | 3.83 ± 0.25 % | 0.02 ± 0.02 | 3.67 % | 0.16 | 4 % | 65.1 % | 5.50 % | 8.04 % |

**Validity range (training ranges in `models/metadata.json`):**
- models: lfm3:1.7b-q4_K_M, granite4.1:3b, granite4.1:8b (model_size_b 1.7 / 3 / 8);
- num_ctx: 2048, 8192; concurrent_requests 1–4; cold_start 0/1; all task types and prompt
  lengths;
- one laptop (§2.1.1); Ollama 0.40.15 / auto-updated.

**Validity limits shown in the UI and to state in the text:**
- Predictions do not transfer to unseen model sizes (LOMO, §2.4.2); extrapolation outside
  the training ranges is blocked (422); unmeasured values inside a range (e.g. `num_ctx`
  4096) are accepted with an `interpolated` warning.
- CPU is not predictable before a run (R² 0.16 app / 0.18 research); shown only as a range.
- GPU memory is almost constant (617–669 MB); its high R² carries little information.
- num_ctx 512 is excluded (prompt truncation).

**General limitations of the study:**
- One laptop; weights mainly in system RAM.
- Simple tasks: 30 tasks, 2 tools, 8 short documents.
- Text-match answer check can accept an answer that mentions the expected value in the
  wrong context.
- Screening under load (57–81 % raw background CPU, all `valid = 0`), one run per task.
- CPU drift within a session (−11 to −13 %), cause unknown; phrasings differ between passes.
- Short runs (< 1.5 s) give `cpu_mean` = 0 (8 + 4 runs).
- System RAM drifts during long sessions, so it is not a feature.
- Group-level resources in experiment_2; CV grouped to avoid leakage.
- Only 3 models and 3 sizes.
- Ollama version not logged per run; phi4-mini's result partly reflects Ollama's tool-call
  parser.
- 3 experiment_2 rows have no GPU memory value.

---

## Appendix. Figure index (`results/figures/`)

| File | Caption | Section |
|---|---|---|
| `1_boxplots_by_task_type.png` | experiment_1: time and resources by task type | 2.3.1 |
| `2_boxplots_by_num_ctx.png` | experiment_1: time and resources by context size | 2.3.1 |
| `3_scatter_prompt_tokens_vs_time.png` | experiment_1: prompt tokens vs total time | 2.3.1 |
| `4_correlation_heatmap.png` | experiment_1: correlation matrix of numeric variables | 2.3.1 |
| `5_predicted_vs_actual.png` | experiment_1, scenario A: predicted vs actual (out-of-fold) | 2.4.2 |
| `6_predicted_vs_actual_pre_run.png` | experiment_1, scenario B: predicted vs actual (out-of-fold) | 2.4.2 |
| `7_permutation_importance_pre_run.png` | experiment_1, scenario B: permutation importance by model | 2.4.2 |
| `8_drift_time_by_pass_experiment_2_granite8b.png` | experiment_2: mean request time by pass, granite4.1:8b | 2.3.1 |
| `8_drift_time_by_pass_experiment_2_granite3b.png` | experiment_2: mean request time by pass, granite4.1:3b | 2.3.1 |
| `8_drift_time_by_pass_experiment_2_lfm3.png` | experiment_2: mean request time by pass, lfm3:1.7b | 2.3.1 |
| `9_quality_vs_time.png` | experiment_2: strict success vs mean time per model and task type (bubble = Ollama RAM) | 2.3.2 |
| `10_strict_by_model_task.png` | experiment_2: strict success by model and task type | 2.3.2 |
| `11_resources_by_model.png` | experiment_2: system CPU, Ollama RAM peak and GPU memory peak by model | 2.3.2 |
| `12_concurrency_ctx_effects.png` | experiment_2: effect of concurrency and num_ctx on time and strict success | 2.3.1 |
| `13_exp2_predicted_vs_actual_B.png` | experiment_2, scenario B (research models): predicted vs actual for 4 targets × 3 models | 2.4.2 |
| `14_shap_beeswarm_total_time_s.png` | SHAP summary, total_time_s (research RandomForest, with num_ctx 512) | 2.5 |
| `14_shap_beeswarm_cpu_mean.png` | SHAP summary, cpu_mean (research XGBoost, with num_ctx 512) | 2.5 |
| `14_shap_beeswarm_ollama_ram_peak_mb.png` | SHAP summary, ollama_ram_peak_mb (research XGBoost, with num_ctx 512) | 2.5 |
| `14_shap_beeswarm_gpu_mem_peak_mb.png` | SHAP summary, gpu_mem_peak_mb (research XGBoost, with num_ctx 512) | 2.5 |
| `15_shap_mean_abs_B.png` | Mean \|SHAP\| per feature for the 4 targets (scenario B, research models) | 2.5 |
