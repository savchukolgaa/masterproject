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

## Quick Benchmark

```powershell
python src/benchmark_test.py
```
