# Plan: #9 README and repository polish

Status: Planned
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
- **Figures.** The figure list is `thesis/CONTEXT.md:525-548` (20 files); all 20 exist in
  `results/figures/` and are tracked. Add a test that every `results/figures/*.png` named in
  `thesis/*.md` exists, so later edits stay consistent.

## Steps
- [ ] 1. Pin `requirements.txt`: for each listed package take the version from
  `venv\Scripts\pip freeze`; check ML versions match `requirements-app.txt` and
  `models/metadata.json`. Check: `pip install -r requirements.txt --dry-run` resolves.
- [ ] 2. Archive unused scripts: `git mv src/migrate_db.py src/archive/migrate_db.py`,
  add `src/archive/README.md` (one line per script: what it did, why archived). Re-check
  each remaining `src/*.py` is reachable from README/tests/.bat; archive any other zero-use
  script found. Check: `pytest` passes, `grep -r migrate_db` hits only the archive.
- [ ] 3. Write `docs/data.md`: DB schema (`experiments`, `runs`, key columns grouped:
  settings, timing, resources, background, quality), `valid` flag meaning, experiment
  names and their source scripts, export/snapshot files and what is git-ignored.
- [ ] 4. README overview: add "Pipeline" section near the top (ordered stages with the
  one command per stage and its output), restructure Usage to follow it, link
  `docs/data.md`, `docs/design.md`, `docs/model_selection.md`, `app/README.md`.
- [ ] 5. README results summary: short table of best model per target with MAE/R² taken
  from `models/metadata.json` / `docs/model_selection.md` (no new numbers), plus 2-3
  key findings and a link to `results/figures/`.
- [ ] 6. Update Project Structure in README (`src/archive/`, `docs/plans/`,
  `docs/data.md`, `results/figures/`, root `.bat` files and what they start).
- [ ] 7. Add `tests/test_repo.py`: every `results/figures/*.png` referenced in
  `thesis/*.md` exists; every relative link in `README.md` points to an existing file.
- [ ] 8. Mark plan Status: Done.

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
- Results summary language? - English in README; Ukrainian stays in `thesis/`.
