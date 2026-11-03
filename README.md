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
- **llama3.2:3b**: the language model under test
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
python src/run_agent_tasks.py --experiment NAME  # agent on 6 tasks (types a, b, c)
python src/export.py                             # runs -> results/runs.csv + summary
```

Before each run the scripts wait up to 60 s for background CPU < 15 %.
If the threshold is not reached the run still happens but is stored with `valid = 0`.

## Data

Results are stored in SQLite (`results/benchmark.db`, not tracked by git):

- `experiments`: `experiment_id`, `name`, `created_at`, `notes`
- `runs`: one row per run (task type, tokens, steps, tool calls, success, timing,
  system/Ollama/GPU resource usage, background load before the run, `valid`)

Runs recorded before the background-load check are in experiment `pilot` with `valid = 0`.
