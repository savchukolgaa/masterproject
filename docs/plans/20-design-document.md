# Plan: #20 Add design document docs/design.md

Status: Implemented
Issue: #20
Branch: feature/20-design-document

## Goal
Add `docs/design.md` with the design document for the SLM agent resource prediction
system, so later issues (training pipeline, predictor, API, web page) have one agreed
reference. The text must match the issue's "Document text" block exactly.

## Approach
- Docs only. One new file: `docs/design.md`. No code, data or layout changes.
- Source of truth is the issue body: the content between the outer ```` ````markdown ````
  fence and its closing ```` ```` ```` fence (the inner ```` ```mermaid ```` block stays as is).
- Extract the text programmatically from `gh issue view 20 --json body` instead of
  retyping it, to avoid transcription errors (Ukrainian locale/encoding on Windows:
  write the file as UTF-8, LF line endings, trailing newline).
- `docs/` already exists (`docs/lab_notebook.md`, `docs/model_selection.md`);
  `docs/design.md` does not exist yet.

## Steps
- [x] 1. Extract the document text from the issue body into `docs/design.md`:
  take the lines strictly between the line ```` ````markdown ```` and the last line
  ```` ```` ````; save as UTF-8 with LF endings. Check: first line is
  `# Design: SLM Agent Resource Prediction System`, last line is
  `10. Dockerfile + compose, README with screenshots.`
- [x] 2. Verify exact match: re-extract the block from the issue into a scratch file and
  `diff` it against `docs/design.md` (normalize CRLF on both sides). Check: no diff.
- [x] 3. Check scope: `git status --short` shows only `docs/design.md` (plus this plan).
- [x] 4. Commit `docs/design.md` with message `Add design document (#20)`.

## Verification
- `diff` of the issue block vs `docs/design.md` is empty.
- `git diff --stat origin/main` lists only `docs/design.md` and `docs/plans/20-design-document.md`.
- After PR is open: view `docs/design.md` on GitHub and confirm the mermaid flowchart
  in section 3 renders.
- No ruff/pytest needed (no code changes).

## Open questions
- Acceptance says "no other files are changed", but this plan file also lives in the
  branch per the project workflow - default: keep the plan; it is a process artifact,
  mention it in the PR description.
- Line endings / trailing newline are not specified - default: LF with one trailing newline.
