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
