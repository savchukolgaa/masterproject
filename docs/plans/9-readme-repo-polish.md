# Plan: #9 README and repository polish

Status: Implemented
Issue: #9
Branch: feature/9-readme-repo-polish

## Goal
Make the repository easy to understand and reproduce:
- README: overview, setup, how to run each step, results summary;
- remove or archive scripts that are no longer used;
- pin versions in `requirements.txt`;
- short docs for the database schema and experiment names;
- check that all figures referenced in the thesis are in the repo.

## Approach
Documentation and housekeeping only; no changes to the ML code, models or app behaviour.

**Do not touch `thesis/ch1.md` and `thesis/intro.md`** (thesis text, to be rewritten for
new content; the user has uncommitted work there). `thesis/CONTEXT.md` is the place where
numbers and Ollama versions must be consistent and may be edited.
`thesis/CONTEXT_uk.md` and `thesis/ml_results_uk.md` may also be edited. In
`ml_results_uk.md` numbers from another scenario (A, B, B+) are never overwritten; add a
short note naming the scenario instead. Unknown Ollama version in Ukrainian files:
"не зафіксовано (Ollama оновлюється автоматично)".

- **README.md** already has Goal, Docker quick start, Hardware, Tools, Project Structure,
  Setup, Usage (per-script sections) and Data (`README.md:1-353`). Missing: a short
  pipeline overview (collect -> export -> snapshot -> train -> app) and a results summary.
  Restructure Usage into ordered pipeline stages instead of rewriting it.
- **Unused scripts.** Reference counts across `src/`, docs, `.bat`, `Dockerfile`:
  `src/migrate_db.py` is referenced nowhere and is a finished one-off migration
  (`src/migrate_db.py:1`). Experiment 1 scripts (`benchmark_test.py`, `analyze.py`,
  `train.py`, `run_agent_tasks.py`, `collect.py`) still produce figures 1-7 and are used by
  `src/train_models.py`/`retrain` (`train.py`), so they stay. Archive = move to
  `src/archive/` with a README line, not delete (keeps history visible for the thesis).
- **requirements.txt** is unpinned (`requirements.txt`). Pin to the versions installed in
  `venv` (`pip freeze` filtered to the direct deps), keeping ML pins equal to
  `requirements-app.txt` and `models/metadata.json` "versions".
- **New doc `docs/data.md`:** tables `experiments` and `runs` from `src/db.py:18-80`
  (column, type, meaning), and experiment names (`pilot`, `experiment_1`,
  `experiment_2_*` per model, cold-start series) with which script writes each and which
  export/snapshot files come from them. Link from README "Data".
- **Ollama version audit (A).** Ollama auto-updates; the version was never logged per
  run. Current local version 0.40.17. Docs disagree: `README.md:94` says 0.40.13,
  `docs/design.md:99` says 0.40.15, `thesis/CONTEXT.md:62` says 0.40.13 for experiment_1
  and screening and 0.40.15 for experiment_2 (and "now 0.40.16"). Read-only audit of
  docs, git history, logs and the DB; record a version per experiment only with evidence,
  otherwise "not recorded (Ollama auto-updates)". The table is shown to the user and
  confirmed **before any file edit** in this issue. No data collection; `models/` and
  `data_snapshots/` are not changed.
- **Single source for metrics (B).** `models/metadata.json` (`targets.<t>.cv`) is the
  source for the deployed models' numbers. Known conflict: CPU R² "about 0.18"
  (`docs/design.md:81`, `docs/plans/28-about-page.md:54`) vs 0.16 ± 0.06
  (`docs/lab_notebook.md:177`, metadata). Numbers from a different evaluation (e.g.
  experiment_2 scenario B in `thesis/ml_results_uk.md`, `thesis/CONTEXT.md:462`) are not
  overwritten; they get a note saying which evaluation they come from.
- **Figures.** The figure list is `thesis/CONTEXT.md:525-548` (20 files); all 20 exist in
  `results/figures/` and are tracked. Add a test that every `results/figures/*.png` named in
  `thesis/*.md` exists, so later edits stay consistent.

## Steps
- [x] 0a. Ollama audit, read-only. Find every Ollama version mention in `README.md`,
  `app/README.md`, `docs/` (incl. `docs/design.md`, `docs/lab_notebook.md`), `thesis/`,
  `models/metadata.json`, `src/db.py` columns. For experiment_1, screening,
  experiment_2 (each night/model) and the drift check, look for evidence in
  `docs/lab_notebook.md`, `git log -S "0.40."`, `results/logs/`, and the DB (read-only
  `SELECT`). Show the table `experiment | version | evidence (file or commit)`; ask the
  user about anything unclear. **Stop here until the user confirms.**
- [x] 0b. After confirmation: state the confirmed version per experiment in `README.md`,
  `docs/design.md`, `thesis/CONTEXT.md`, `thesis/CONTEXT_uk.md`, `thesis/ml_results_uk.md`
  (unknown -> "not recorded (Ollama auto-updates)"). Add a limitation to
  `docs/design.md`: Ollama updated itself between experiments (0.40.13, 0.40.15, 0.40.17
  seen in the docs) and the version was not logged per run; name it as a possible factor
  in the CPU drift (-11..13 %), not a confirmed cause. Check: `grep -rn "0\.40\."` shows
  no contradictions.
- [x] 0c. Metrics consistency: list every R²/MAE/RMSE stated for the deployed models in
  `README.md`, `app/` (pages, About text, warnings), `docs/`, `thesis/`; compare with
  `models/metadata.json`. Replace conflicting numbers (e.g. CPU R² 0.18 -> 0.16) with the
  metadata values, same rounding as the surrounding text. Numbers from other evaluations
  stay, with a note on their source. Check: `pytest` (About/web tests may assert texts).
- [x] 1. Pin `requirements.txt`: for each listed package take the version from
  `venv\Scripts\pip freeze`; check ML versions match `requirements-app.txt` and
  `models/metadata.json`. Check: `pip install -r requirements.txt` + `pip check` (pip 21 has no `--dry-run`).
- [x] 2. Archive unused scripts: `git mv src/migrate_db.py src/archive/migrate_db.py`,
  add `src/archive/README.md` (one line per script: what it did, why archived). Re-check
  each remaining `src/*.py` is reachable from README/tests/.bat; archive any other zero-use
  script found. Check: `pytest` passes, `grep -r migrate_db` hits only the archive.
- [x] 3. Write `docs/data.md`: DB schema (`experiments`, `runs`, key columns grouped:
  settings, timing, resources, background, quality), `valid` flag meaning, experiment
  names and their source scripts, export/snapshot files and what is git-ignored.
- [x] 4. README overview: add "Pipeline" section near the top (ordered stages with the
  one command per stage and its output), restructure Usage to follow it, link
  `docs/data.md`, `docs/design.md`, `docs/model_selection.md`, `app/README.md`.
- [x] 5. README results summary: short table of best model per target with MAE/R² taken
  from `models/metadata.json` / `docs/model_selection.md` (no new numbers), plus 2-3
  key findings and a link to `results/figures/`.
- [x] 6. Update Project Structure in README (`src/archive/`, `docs/plans/`,
  `docs/data.md`, `results/figures/`, root `.bat` files and what they start).
- [x] 7. Add `tests/test_repo.py`: every `results/figures/*.png` referenced in
  `thesis/*.md` exists; every relative link in `README.md` points to an existing file.
- [x] 8. Mark plan Status: Implemented.

## Verification
- `pytest` (config in `pyproject.toml`) passes, including the new `tests/test_repo.py`.
- Open README on GitHub (PR preview): links and images resolve.
- No data files in the diff (`*.db`, `results/exports/`, `results/logs/`).
- No collection scripts are run.

## Open questions
- Archive or delete unused scripts? - Archive to `src/archive/`.
- Pin `requirements.txt` exactly (`==`) or with `~=`? - Exact `==`, as in
  `requirements-app.txt`.
- Should the root `start_exp2_*.bat` / `status_exp2.bat` move to `scripts/`? - Keep in
  place (referenced by README and run habits); only document them.
- Ollama version per experiment where evidence is missing? - Ask the user at step 0a;
  never guess.
- Results summary language? - English in README; Ukrainian stays in `thesis/`.
