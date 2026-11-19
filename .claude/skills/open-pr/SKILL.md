---
name: open-pr
description: >-
  Open a GitHub pull request against main for an implemented branch feature/<number>-<slug>,
  using the issue and its plan in docs/plans for the description. Never merges.
  Use when the user asks to open/create a PR, e.g. "/open-pr 12" or "/open-pr".
---

# Open Pull Request

Open a pull request against `main` for the current feature branch.

If no issue number is given, take it from the branch name (`feature/<number>-<slug>`). If the
branch has no issue number (e.g. a maintenance branch), open the PR without `Closes #N`.

## Rules

- **Never merge** the PR. Merging is done by the user.
- Never open a PR from `main` and never push to `main`.
- Title, body, and commits in **English**. No calendar dates.
- Plans in `docs/plans/` stay in the repo.

## Procedure

1. **Auth**: run `gh auth status`. If not authenticated, stop and tell the user to run
   `! gh auth login`. Do not change credentials yourself.
2. **Branch and readiness**:
   - Current branch must not be `main`.
   - `git status` must be clean except for files that must never be committed
     (`*.db`, `results/exports/`, `results/logs/`, `masterprosses.md`, `requirements_documents/`)
     and unrelated changes the user left; never stage those.
   - Check `git log --oneline origin/main..HEAD` and `git diff --stat origin/main...HEAD` for
     unexpected files.
   - If a plan exists, it should say `Status: Implemented`; otherwise warn the user.
   - Check for an existing PR: `gh pr list --head <branch>`. If one exists, report its URL and stop.
   - Push: `git push -u origin <branch>`.
3. **Write the PR body** to a temporary file outside the repository:
   ```markdown
   ## Summary
   - <what changed and why, 2-5 bullets>

   ## How to test
   1. <commands or steps, e.g. `venv/Scripts/python -m streamlit run app/<entry>.py`, open page X>
   2. <expected result>

   ## Screenshots
   <for UI changes: screenshots of the affected Streamlit pages; otherwise "N/A (no UI changes)">

   Plan: docs/plans/<number>-<slug>.md

   Closes #<number>
   ```
4. **Create the PR**:
   ```bash
   gh label list   # create `review` if missing: gh label create review --color 1d76db --description "In review"
   gh pr create --base main --head <branch> --title "#<number>: <title>" --body-file <tmp-file> --label review
   ```
   Add area labels from the issue (`data`, `ml`, `app`, `thesis`). If the issue has
   `in-progress`, switch it to `review`.
5. **Report**: the PR URL and a short summary. Do not merge.
