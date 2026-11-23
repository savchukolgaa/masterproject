# Archived scripts

Scripts that are no longer part of the pipeline. They are kept for the record of how the
data was produced; they are not maintained and may not run from this folder (they import
modules from `src/`).

| Script | What it did | Why archived |
|---|---|---|
| `migrate_db.py` | One-off migration of the early step 2/3 tables (`runs`, `agent_runs`) into the `experiments`/`runs` schema; old rows went into experiment `pilot` with `valid = 0`. | The migration is done; nothing calls it. |
