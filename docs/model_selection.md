# Model Selection for the Thesis Agent

**Decision: `granite4.1:3b`** (IBM Granite 4.1, 3B parameters, Q4_K_M, 2.1 GB download).

## Requirements

- Runs locally with Ollama on an i7-8565U, 16 GB RAM and a GTX 1050 Max-Q (2 GB VRAM).
- Supports tool calling in Ollama ("tools" tag in the Ollama library).
- Small model of 3-4B parameters with 4-bit quantization that fits in 16 GB RAM.
- From an actively maintained model family.
- Works within the agent limits: `num_ctx` 2048, 256 tokens per response, at most 5 steps.

## Candidates

| Model | Size | Thinking mode | Download | Notes |
|---|---|---|---|---|
| `llama3.2:3b` | 3B | no | 2.0 GB | Baseline used in steps 1-4; last updated 2 years ago |
| `granite4.1:3b` | 3B | no | 2.1 GB | Updated 5 months ago |
| `qwen3.5:4b-q4_K_M` | 4B | yes | 3.3 GB | Updated 2 weeks ago; run with `think=False` + `/no_think` |

Not selected as candidates:

- `qwen3:4b`: with Ollama 0.40.13, neither `think=False` nor `/no_think` stops it from
  reasoning, and the reasoning uses up the 256-token limit before any tool call.
- `gemma4:e4b`: needs about as much RAM as an 8B model (6.6 GB download).
- `granite4.1:8b`: held in reserve in case no small model passed. It was not needed.

## Method

- **Agent:** `src/agent.py`, with two tools (a calculator and keyword search over 8 local
  documents) and the same system prompt for every model.
- **Settings:** temperature 0, `num_ctx` 2048, 256 tokens per response, at most 5 steps.
- **Task types:**
  - (a) A general-knowledge question that needs no tool.
  - (b) A task that needs exactly one tool call.
  - (c) A multi-step task: search the documents, then calculate with the numbers found.
- **Metrics:**
  - `success`: the final answer contains the expected value. A response cut off at the
    token limit counts as a failure.
  - `success_strict`: `success`, and the tools were used as intended for the task type:
    - (a) no tool calls;
    - (b) exactly one call, to the expected tool;
    - (c) `search_documents`, then a `calculator` call in a later step whose result equals
      the expected value.
- **Experiments:**
  - `model_select` (v1): 4 phrasings per type, 10 runs per type (phrasings repeated),
    30 runs per model, so 12 distinct tasks.
  - `model_select_v2`: 10 distinct phrasings per type, one run each, so 30 distinct
    tasks per model. These include the 12 from v1. llama3.2:3b was not re-run.
- **Selection criterion (set before the runs):**
  1. Highest overall `success_strict`.
  2. At least 50 % strict success in every task type.
  3. Average total time per request under about 30 s.
  4. On a tie, the faster or lighter model wins.
- **Load:** the runs did not wait for an idle machine; this test measures behaviour only.

## Results

### v1: `model_select` (12 distinct tasks, 30 runs per model)

| Model | Strict a | Strict b | Strict c | Strict overall | Avg time (s) | Tok/s | Ollama RAM peak (MB) | Passes |
|---|---|---|---|---|---|---|---|---|
| granite4.1:3b | 100 % | 100 % | 100 % | 100 % | 8.3 | 8.5 | 2999 | yes |
| qwen3.5:4b-q4_K_M | 100 % | 100 % | 100 % | 100 % | 15.7 | 5.8 | 3784 | yes |
| llama3.2:3b (baseline) | 0 % | 100 % | 0 % | 33 % | 8.0 | 11.0 | 3077 | no |

### v2: `model_select_v2` (30 distinct tasks, 1 run each)

| Model | Strict a | Strict b | Strict c | Strict overall | Answer correct | Avg time (s) | Tok/s | Ollama RAM peak (MB) | Passes |
|---|---|---|---|---|---|---|---|---|---|
| **granite4.1:3b** | 100 % | 100 % | 80 % | **93 %** | 100 % | **8.4** | 8.6 | 2293 | yes |
| qwen3.5:4b-q4_K_M | 100 % | 100 % | 60 % | 87 % | 97 % | 21.4 | 3.8 | 4097 | yes |

### Failures in v2 (all type c)

- **granite4.1:3b, 2 failures.** It searched correctly, then did the arithmetic itself
  instead of calling the calculator. Both answers were correct.
  - The total number of 2024 publications (7 + 2).
  - The difference between the two project budgets (186000 − 72000).
- **qwen3.5:4b, 4 failures.**
  - **Three runs:** it sent two searches in one step, then did the arithmetic itself.
    The answers were correct. The tasks were Borealis RAM (3 × 64), Helios processors
    (12 × 2) and the 2024 publications (7 + 2).
  - **One run:** it used the calculator but converted kW to W. It answered €25,200
    instead of €25.20 for 24 hours of Helios electricity.

Failures on llama3.2:3b in v1, for comparison:

- **Type a:** it called a tool on every simple question.
- **Type c:** it sent the search and the calculator call in the same step, so the
  calculator input was made up before the search result was available.

## Decision

**`granite4.1:3b`** has the highest overall strict success in v2 (93 % vs 87 %). It
scores at least 80 % in every task type and averages 8.4 s per request, so it meets
every part of the criterion without a tie-break. It is also the faster and lighter
candidate: 2.5× faster than qwen3.5:4b, with a lower RAM peak and no thinking mode
to manage.

The remaining weakness is the one shown by the failures: on simple arithmetic after a
search it sometimes skips the calculator. Its answers stay correct when it does.

The medium (7-8B) model was not evaluated, because a small model passed the criterion.

## Screening for experiment_2 (`model_screening`)

After the topic changed to the functional efficiency of small language models, a second
test chose a **set** of models for experiment_2 instead of one winner.

**Candidates:** 4-bit (Q4_K_M), tool-calling, thinking off. The 1.7–8B models come from
five vendors.

**Setup:** the same as v2, so 30 distinct tasks per model (10 per type), temperature 0,
`num_ctx` 2048, 256 tokens per response and at most 5 steps. Other models were unloaded
before each model's runs (`ollama stop`), so the Ollama RAM peak covers one model only.

- **Thinking:** for lfm3 and qwen3.5, thinking is turned off with `think=False`. Qwen's
  `/no_think` switch is now added only for qwen models.
- **lfm3 check:** a probe confirmed that with `think=False`, lfm3 returns an empty thinking
  channel and no `<think>` tags. llama3.2:1b was therefore not needed as a fallback.

**Inclusion rule (fixed before the test):**
1. The model fits in 16 GB RAM.
2. Its overall strict success is at least 30 %.

From the models that pass, keep a spread across sizes and vendors, with at most 5 models.

### Results

| Model | Vendor | Size | Strict a | Strict b | Strict c | Strict overall | Answer correct | Avg time (s) | Tok/s | Ollama RAM peak (MB) | Rule |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lfm3:1.7b-q4_K_M | Liquid AI | 1.7B | 60 % | 100 % | 30 % | 63 % | 97 % | 6.6 | 17.4 | 1321 | pass |
| llama3.2:3b | Meta | 3B | 10 % | 100 % | 0 % | 37 % | 87 % | 9.6 | 7.7 | 3216 | pass |
| granite4.1:3b | IBM | 3B | 100 % | 100 % | 80 % | **93 %** | 100 % | 10.0 | 6.6 | 2293 | pass |
| phi4-mini:3.8b-q4_K_M | Microsoft | 3.8B | 100 % | 0 % | 0 % | 33 % | 47 % | 14.7 | 6.3 | 3201 | pass (borderline) |
| qwen3.5:4b-q4_K_M | Alibaba | 4B | 100 % | 100 % | 60 % | 87 % | 97 % | 21.6 | 3.9 | 4071 | pass |
| granite4.1:8b | IBM | 8B | 60 % | 100 % | 90 % | 83 % | 100 % | 27.4 | 2.5 | 4958 | pass |

All six models fit in memory and reach at least 30 % strict success, so all six pass the
rule. The rule allows at most 5, so one model has to be dropped.

### Failure patterns

- **phi4-mini:3.8b:** it made **no executed tool call** in 30 runs. It writes the call
  as JSON text in the answer, and Ollama 0.40.13 does not parse that format into a tool
  call. Its 33 % comes only from type a. On type b it sometimes did the arithmetic itself.
- **llama3.2:3b:**
  - **Type a:** it calls a tool on almost every simple question.
  - **Type c:** it sends the search and the calculator call in the same step, so the
    calculation is made up before the search result is available.
- **lfm3:1.7b:**
  - **Type c:** it searches, often twice, and then does the arithmetic itself.
  - **Type a:** it sometimes searches the documents for general-knowledge questions. In
    one run it looped on searches until the 5-step limit.
- **granite4.1:8b:**
  - **Type a:** it calls a tool on 4 of 10 simple questions, more often than
    granite4.1:3b.
  - **Type c:** 9 of 10 correct.
- **qwen3.5:4b and granite4.1:3b:** the same type c failures as in v2. They skip the
  calculator, and in one qwen3.5 run there was a kW→W error.

### Final set for experiment_2

**Final: lfm3:1.7b, granite4.1:3b, granite4.1:8b** (3 models).

The author reduced the set from the 5 proposed below to 3. The set keeps:
- **Size range:** 1.7B, 3B and 8B, the smallest and the largest size allowed.
- **A same-family comparison:** granite4.1:3b vs granite4.1:8b.
- **Two vendors:** Liquid AI and IBM.
- **A spread of tool-use quality:** 63 %, 83 % and 93 % strict.

The screening results of qwen3.5:4b, llama3.2:3b and phi4-mini:3.8b stay in the table
above. Those three are not used in experiment_2.

**experiment_2 with this set:** every model gets the same full grid, run as its own
session, one per night:
- **Grid:** 6 passes, 486 groups and 1134 requests per model, with the same groups,
  phrasings and order for each.
- **Estimated time:** about 3.1 h for granite4.1:3b, 4.8 h for lfm3:1.7b and 8.5 h for
  granite4.1:8b.

**Dry test (`dry_run_3`, 10 groups, 22 requests):** every model, `num_ctx` and
concurrency level ran without errors. The model's thinking channel was empty, but its
answers are long:
- **lfm3:1.7b output:** about 5× as many tokens as granite4.1:3b (on average 163 vs 33),
  and it often starts with a restatement of the question ("The user asks: ...").
- **lfm3:1.7b speed:** with `num_predict` 512, its warm time per request is about 1.65×
  that of granite4.1:3b, although its token rate is about 2× higher.
- None of its answers hit the token limit.

#### Earlier proposal (5 models)

**Proposed: lfm3:1.7b, llama3.2:3b, granite4.1:3b, qwen3.5:4b, granite4.1:8b** (5 models, four vendors, 1.7–8B).

**Dropped: phi4-mini:3.8b.** It and llama3.2:3b are the two borderline models (33 % and
37 %), and phi4-mini was dropped for three reasons:
- **No working agent loop:** it never completed a tool call, so on type b and c tasks
  its runs end after one step. Those resource measurements would not describe an agent.
- **Its size is covered:** qwen3.5:4b, also about 4B, is in the set.
- **Lowest strict score:** at 33 % it is the lowest of the six, and its answer
  correctness (47 %) is far below the others.

That set would have kept:
- **Size range:** 1.7B, 3B, 4B and 8B.
- **A same-family comparison:** granite4.1:3b vs granite4.1:8b.
- **A spread of tool-use quality:** from 37 % to 93 % strict, which is useful for studying
  functional efficiency.

### Screening limitations

- **Heavy background load:** raw background CPU before the runs averaged 57–81 %. That
  includes the agent's own processes, since the test did not wait for an idle machine. All
  runs are `valid = 0`, so time, tokens/s and RAM are rough values for comparing models,
  not measurements. experiment_2 measures them properly.
- **One run per task:** 30 tasks with one run each at temperature 0, so one task is 10
  percentage points of a type score.
- **phi4-mini's result partly reflects the setup:** Ollama's parser for this model's tool
  format may be the cause, not the model alone.

## Limitations

- **Few tasks.** v1 had only 12 distinct tasks, and v2 has 30. One task is 10
  percentage points of a type score in v2.
- **Little repetition.** At temperature 0, repeated runs of a phrasing give the same
  result, so v1's 30 runs per model are effectively 12 tests.
- **Times measured under load.** Background CPU averaged about 30 % in v2, and only 1 of
  30 runs per model started below 15 %. Times, tokens/s and RAM are therefore
  approximate. For example, granite's RAM peak was 2999 MB in v1 and 2293 MB in v2.
- **Narrow setup.** There is one agent design, one system prompt and two simple tools
  over 8 short documents. The results may not carry over to other tools, longer
  contexts or larger task sets.
- **Strictness depends on the task.** Some type c tasks need only trivial arithmetic
  (7 + 2), which invites the model to skip the calculator.
- **Text-match answer check.** It looks for the expected value in the answer, which can
  in principle accept an answer that mentions it in the wrong context.
