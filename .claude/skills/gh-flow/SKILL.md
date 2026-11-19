---
name: gh-flow
description: Issue → plan → branch → small commits → local check → PR workflow with gh. Invoke as /gh-flow <short task description>.
---

# gh-flow

Input: `$ARGUMENTS` is a short task description.

Follow the project rules in `CLAUDE.md` at every step. Before starting, run `gh auth status`.
If gh is not authenticated, stop and tell the user what is missing. Do not change any
credentials or settings.

## 1. Issue

Create the issue with `gh issue create --label todo`:

- **Title:** short, imperative.
- **Body:**
  - `## Goal`: one or two sentences.
  - `## Acceptance`: a checklist (`- [ ] ...`) of results that can be checked.

Save the issue number as N.

## 2. Plan

Post a comment on the issue with `gh issue comment N`:

- **Files to touch:** each file, marked new or changed.
- **Steps:** a numbered list.
- **Risks:** what could break, data or run side effects.

**Stop and wait for the user's "OK"** if the plan touches more than 5 files or changes any
existing script (anything already in `src/`, `*.ps1`, `*.bat`). Show the plan in the reply
and end the turn. Without either condition, continue.

## 3. Branch

```
git switch main && git pull --ff-only
git switch -c feature/N-<slug>
gh issue edit N --remove-label todo --add-label in-progress
```

`<slug>` is 2 to 5 lowercase words from the title, joined with `-`.

## 4. Implement

- Make small commits, one logical change each.
- Every message references the issue, for example `Add X to Y (#N)`.
- End each message with the attribution line required by the session.
- Stage files by name. Never `git add -A` or `git add .`.
- Never commit data or the files listed in `CLAUDE.md`.

## 5. Check locally

Run the app or the relevant script (for example `venv\Scripts\python src/<script>.py ...`) and
confirm it works.

- Never start an Ollama collection run (`collect*.py`, `start_*.bat`, `start_collection.ps1`)
  without asking.
- List exactly what was checked and the result. Report failures as failures.

## 6. Pull request

```
git push -u origin feature/N-<slug>
gh pr create --base main --title "<title> (#N)" --body "<body>"
gh issue edit N --remove-label in-progress --add-label review
```

If the `review` label does not exist, create it first:
`gh label create review --description "In review" --color 1d76db`.

PR body:

- `## Summary`: what changed.
- `## How to test`: the commands to run.
- `## Screenshots`: only if there is UI or new figures.
- `Closes #N`
- End with the attribution line required by the session.

## 7. Reply

Give the issue link, the PR link and a 5-line summary.

**Never merge the PR. Never push to main.**
