# Topic and Plan

## Official title

**System for Predicting Hardware Resource Usage (CPU, RAM, GPU) by a Local SLM Agent Using Small Language Models**

Ukrainian: «Система прогнозування використання апаратних ресурсів (CPU, RAM, GPU) засобами малих мовних моделей локальним SLM агентом»

## Supervisor's comments

- Small language models (SLMs) up to 8B parameters are acceptable.
- Very small models (under 1B) are not mandatory.
- The student chooses which hardware resources to measure and predict.

## Goal

Measure how well small language models work as local tool-using agents, how many hardware
resources (CPU, RAM, GPU, time) they use while doing it, and build machine-learning models
that predict this resource use from the parameters of a run.

## Object

A local LLM agent (Ollama, tool calling) running small language models on consumer hardware
(Intel i7-8565U, 16 GB RAM, GTX 1050 Max-Q 2 GB).

## Subject

The relationship between a model, its run settings (context size, prompt length, concurrent
requests, task type) and its functional result (task success), and the hardware resources
it consumes.

## Tasks

1. Build a local agent with tools and a reproducible measurement setup (CPU, RAM, GPU,
   timing, background-load control).
2. Choose candidate SLMs (1–8B, different sizes and vendors) by a criterion fixed in advance.
3. Collect resource and success data over a designed grid of factors.
4. Analyse the data: distributions, factor effects, data-quality issues.
5. Define functional-efficiency metrics (success per second, success per GB RAM,
   tokens per second per GB) and compare the models.
6. Train and compare prediction models (linear regression, Random Forest, XGBoost) for
   time and resource use, with and without information available only after a run.
7. Interpret the models (permutation importance, SHAP).
8. Draw conclusions on which models and settings give the best efficiency on limited
   hardware.

## Thesis outline

- **Introduction:** relevance, goal, object, subject, tasks, methods, novelty.
- **Chapter 1. Background:** small language models, LLM agents and tool calling, local
  inference (Ollama, quantization, context), resource monitoring, related work.
- **Chapter 2. Methodology:** agent design, task set (types a/b/c), success metrics,
  measurement setup, background-load control, experiment design.
- **Chapter 3. Model selection and screening:** candidates, inclusion rule, results,
  final model set.
- **Chapter 4. Experiments and data analysis:** experiment_1 and experiment_2, data quality,
  factor effects, functional-efficiency comparison.
- **Chapter 5. Prediction of resource consumption:** features, scenarios (pre-run vs
  post-run information), models, validation, results, interpretation (permutation
  importance, SHAP).
- **Conclusions:** results per task, practical recommendations, limitations, future work.

## Plan (ordered stages)

| Stage | Name | Status |
|---|---|---|
| 1 | Setup: environment, agent, monitoring, database | done |
| 2 | Model selection (single model for experiment_1) | done |
| 3 | experiment_1: data collection with granite4.1:3b | done |
| 4 | Analysis and first ML models (scenarios A/B) | done |
| 5 | Model screening: choose 4–5 SLMs | done |
| 6 | experiment_2: several models and wider factors | next |
| 7 | ML on the full data, efficiency metrics, SHAP | planned |
| 8 | Thesis text, chapters 1–5 | planned |
| 9 | Polish: README, figures, repository | planned |
