---
name: create-issue
description: >-
  Create well-defined GitHub issues in this repo using a short template (Goal, Context, Acceptance).
  Use when the user asks to create, file, or open a GitHub issue, or to turn a spec/notes file into issues.
---

# Create GitHub Issue

Create one or more GitHub issues for this repository (master's thesis: predicting CPU/RAM/GPU usage
of a local Ollama LLM agent with small ML models; Python + Streamlit).

This skill only talks to GitHub. It never creates branches and never writes files inside the
repository (temporary files go to the scratchpad or system temp directory).

## Input

- A free-text description of one piece of work, or
- A path to a spec/notes file that should be split into several issues.

If the input is too vague to write a goal and acceptance criteria, ask before creating anything.

## Rules

- Write titles and bodies in **English**. Short imperative title, no issue number, no dates.
- No calendar dates anywhere; refer only to stage names and their order.
- One issue = one deliverable that fits in one PR. When splitting a spec, keep issues independent
  where possible and mention dependencies as `Depends on #N`.
- Never put secrets, raw data, or contents of `requirements_documents/` or `masterprosses.md` in an issue.

## Body template

```markdown
## Goal
<one or two sentences: what should exist or work after this issue is done, and why>

## Context
<relevant files/modules (src/, app/, thesis/), data, prior issues, constraints>

## Acceptance
- [ ] <verifiable criterion>
- [ ] <verifiable criterion>
```

## Labels

Required labels: `todo`, `in-progress`, `review`, `done` (status) and `data`, `ml`, `app`, `thesis` (area).

1. Run `gh label list`. Create any missing required label, e.g.:
   ```bash
   gh label create review --color 1d76db --description "In review"
   gh label create data   --color 5319e7 --description "Data collection and processing"
   gh label create ml     --color 0e8a16 --description "ML models and evaluation"
   gh label create app    --color f9d0c4 --description "Streamlit app"
   gh label create thesis --color bfd4f2 --description "Thesis text"
   ```
2. Every new issue gets `todo` plus one or more area labels picked from `gh label list`.

## Procedure

1. Check labels as above and existing issues (`gh issue list --state all`) to avoid duplicates.
2. Write the body to a temporary file outside the repository.
3. Run:
   ```bash
   gh issue create --title "<title>" --body-file <tmp-file> --label "todo,<area>"
   ```
4. Report the created issue URL(s) and titles as a short list.
