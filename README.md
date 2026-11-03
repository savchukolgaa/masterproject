# Analysis and Prediction of Computational Resource Usage by an AI Agent Using Machine Learning Methods

Master's thesis project.

## Goal

Collect CPU, memory, GPU, and timing metrics while an LLM-based AI agent runs locally, then use machine learning to analyze and predict how many resources the agent will use for a given task.

## Hardware

| Component | Specification |
|-----------|---------------|
| CPU       | Intel Core i7-8565U |
| RAM       | 16 GB |
| GPU       | NVIDIA GeForce GTX 1050 Max-Q (2 GB VRAM) |
| OS        | Windows 11 |

## Tools

- **Python 3.10.2**
- **Ollama 0.40.13**: local LLM runtime
- **granite4.1:3b**: the agent model, chosen for the thesis
  (see [docs/model_selection.md](docs/model_selection.md))
- **llama3.2:3b**: the baseline model from the early steps
- **ollama** (Python library): client for the Ollama API
- **psutil**: system resource monitoring
- **pandas**: data processing and analysis

## Project Structure

```
src/        source code
data/       collected raw data (not tracked by git)
results/    experiment results
docs/       documentation
```

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```powershell
python src/benchmark_test.py --experiment NAME   # single-prompt benchmark
python src/run_agent_tasks.py --experiment NAME [--model MODEL] [--prompt default|strong]
                                                 # agent on 6 tasks (types a, b, c)
python src/compare.py --experiment NAME [--valid-only]  # compare model/prompt configs
python src/model_select.py --model MODEL [--think-off] --experiment NAME  # selection test
python src/model_select.py --report --experiment NAME
python src/export.py                             # runs -> results/runs.csv + summary
python src/collect.py --experiment experiment_1 [--hours 8] [--limit N]  # data collection
```

`collect.py` runs granite4.1:3b over a grid of 810 combinations:

- the 30 tasks (10 phrasings per type)
- × `num_ctx` (1024, 2048, 4096)
- × max response tokens (128, 256, 512)
- × prompt length (short, or medium/long with neutral padding text)

It uses temperature 0.7, runs the combinations in shuffled order, and does one request
at a time.

- **Resume:** re-running with the same experiment name skips combinations that are
  already saved.
- **Log:** progress goes to `results/logs/<experiment>.log`.
- **Stop:** the session ends after `--hours` or when the grid is done.
- **Sleep:** Windows idle sleep is blocked while it runs.

Two success metrics are stored per agent run:

- `success`: the final answer contains the expected value.
- `success_strict`: `success` and the tools were used as intended for the task type.
  Type a must make no tool calls. Type b must make exactly one call, to the right tool.
  Type c must call `search_documents` and then, in a later step, `calculator` with a
  result equal to the expected value.

For `qwen3:4b`, thinking is turned off with `think=False` plus Qwen3's `/no_think`
switch in the user message. With Ollama 0.40.13, `think=False` alone does not stop the
model from using up the 256-token limit on reasoning before it calls a tool.

Before each run the scripts wait up to 60 s for background CPU < 15 %.
If the threshold is not reached the run still happens but is stored with `valid = 0`.

## Data

Results are stored in SQLite (`results/benchmark.db`, not tracked by git):

- `experiments`: `experiment_id`, `name`, `created_at`, `notes`
- `runs`: one row per run (task type, tokens, steps, tool calls, success, timing,
  system/Ollama/GPU resource usage, background load before the run, `valid`)

Runs recorded before the background-load check are in experiment `pilot` with `valid = 0`.
