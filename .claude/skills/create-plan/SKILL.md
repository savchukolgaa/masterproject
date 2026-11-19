---
name: create-plan
description: >-
  Create a markdown implementation plan for a GitHub issue and save it in docs/plans/<number>-<slug>.md
  on branch feature/<number>-<slug>.
  Use when the user asks to plan an issue, e.g. "/create-plan 12" or "make a plan for issue #12".
---

# Create Implementation Plan

Turn a GitHub issue into a concrete, step-by-step plan saved as `docs/plans/<number>-<slug>.md`.
Do not write application code in this skill, only the plan.

If no issue number is given, ask for one.

## Rules

- Work in the main checkout. No git worktrees.
- Branch: `feature/<number>-<slug>` (short kebab-case slug from the issue title). Never commit or push to `main`.
- Write the plan in **English**. No calendar dates; only stage names and their order.
- Plans are kept in the repo after the PR (they are not deleted).
- Never run data collection (`collect*.py`, `start_*.bat`, `start_collection.ps1`) to answer questions.

## Procedure

1. **Gather context**
   - `gh issue view <number> --comments`; open any `Depends on #N` issues.
   - Explore relevant code (`src/`, `app/`, `thesis/`, `docs/`) and follow existing conventions.
   - Resolve open questions from the code before asking; cite files as `path:line`.
2. **Prepare the branch**
   - `git status`: if there are uncommitted changes unrelated to this issue, stop and ask.
   - `git fetch origin`, then create or reuse the branch:
     ```bash
     git switch feature/<number>-<slug> 2>/dev/null || git switch -c feature/<number>-<slug> origin/main
     ```
3. **Write the plan** to `docs/plans/<number>-<slug>.md` (create `docs/plans/` if missing; update the plan if it exists):
   ```markdown
   # Plan: #<number> <issue title>

   Status: Planned
   Issue: #<number>
   Branch: feature/<number>-<slug>

   ## Goal
   <from the issue>

   ## Approach
   <short design: files/modules touched, data used, key decisions>

   ## Steps
   - [ ] 1. <small, verifiable step: files + what changes + how to check>
   - [ ] 2. ...

   ## Verification
   <ruff/pytest if present in the repo; otherwise which script or app page to run and what to look at>

   ## Open questions
   <question - recommended default>
   ```
4. **Commit and report**
   ```bash
   git add docs/plans/<number>-<slug>.md
   git commit -m "Add implementation plan for #<number>"
   ```
   If the issue has label `todo`, switch it to `in-progress`
   (`gh issue edit <number> --remove-label todo --add-label in-progress`).
   Report briefly: plan path, branch, step summary, open questions with defaults. Suggest `/implement <number>`.
