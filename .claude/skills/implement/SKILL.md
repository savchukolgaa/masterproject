---
name: implement
description: >-
  Implement a GitHub issue by following its plan in docs/plans, committing to branch
  feature/<number>-<slug>, then push. Use when the user asks to implement an issue, e.g. "/implement 12".
---

# Implement Issue From Plan

Implement a GitHub issue by following `docs/plans/<number>-*.md`. Python + Streamlit project.

If no issue number is given, ask for one.

## Forbidden

- Never run data collection through Ollama: `collect*.py`, `start_*.bat`, `start_collection.ps1`.
- Never commit: `*.db`, `results/exports/`, `results/logs/`, `masterprosses.md`, `requirements_documents/`.
  Check `git status` before every commit and stage files explicitly (no `git add -A` / `git add .`).
- Never commit or push to `main`. No git worktrees.

## Rules

- Code, comments, commits, and docs in **English**. `thesis/*.md` and app UI text stay in Ukrainian.
- No calendar dates in documents; only stage names and their order.
- Code goes in `src/` (analysis, models, scripts) and `app/` (Streamlit app). Follow existing style.
- Keep changes scoped to the plan; note anything extra under "Open questions" in the plan.

## Procedure

1. **Branch**: switch to `feature/<number>-<slug>` (the branch named in the plan). If no plan
   exists, stop and suggest `/create-plan <number>`. If the working tree has unrelated changes, stop and ask.
2. **Environment**:
   ```bash
   python -m venv venv            # only if venv/ is missing
   venv/Scripts/python -m pip install -r requirements.txt   # Windows; venv/bin/python on Linux/macOS
   ```
   Use `venv/Scripts/python` for every command below.
3. **Load plan and issue**: read the plan and `gh issue view <number> --comments`. Resolve open
   questions from the code; ask only if a decision is genuinely the user's.
4. **Implement step by step**: for each unchecked step:
   - Make the change.
   - Verify (see below).
   - Tick the step (`- [x]`) in the plan.
   - Commit the step's files together with the plan: `git commit -m "#<number>: <step summary>"`.
5. **Final verification**: run all available checks, verify every acceptance criterion from the
   issue, set `Status: Implemented` in the plan, commit.
6. **Push and report**: `git push -u origin feature/<number>-<slug>`. Report commits and exactly
   what was checked and how. Suggest `/open-pr <number>`.

## Verification

- If the repo has ruff config (`ruff.toml`, `pyproject.toml` with `[tool.ruff]`) or ruff in
  `requirements.txt`: `venv/Scripts/python -m ruff check src app`.
- If the repo has tests (`tests/`, `test_*.py`) and pytest is installed: `venv/Scripts/python -m pytest`.
- Otherwise run the changed script (`venv/Scripts/python src/<script>.py`, never a collection
  script) or the app locally (`venv/Scripts/python -m streamlit run app/<entry>.py`) and check the
  affected output or page.
- Always report which checks ran, which were skipped and why.
