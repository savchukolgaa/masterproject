# Plan: #30 Add Dockerfile, compose and README with screenshots

Status: Implemented (except step 9: screenshots wait for #28)
Issue: #30
Branch: feature/30-docker-readme

## Goal
Make the app reproducible with one command and documented for a portfolio demo.

- `docker compose up` starts the app and the page opens.
- README explains run, retrain and limits, with screenshots.
- The image contains no `*.db`, logs or exports.

## Approach
- **One container, no external services** (`docs/design.md:26`, `docs/design.md:70`, step 10 at
  `docs/design.md:122`). The app needs only `app/`, `src/`, `models/` and
  `data_snapshots/experiment_2_snapshot.csv` (`src/predictor/store.py:10-12`,
  `src/retrain.py:25-29`). No Ollama.
- **Separate, pinned app requirements.** `requirements.txt` is unpinned and includes
  collection/analysis packages (`ollama`, `psutil`, `matplotlib`, `openpyxl`, `pytest`).
  Add `requirements-app.txt` with only the runtime packages, pinned to the versions in
  `models/metadata.json` (`scikit-learn 1.7.2`, `xgboost 3.2.0`, `pandas 2.3.3`,
  `numpy 2.2.6`, `joblib 1.6.0`), plus `matplotlib` (imported at module level by
  `src/train.py:32`, reached via `/retrain`), `fastapi`, `uvicorn`, `python-multipart`.
  `shap` is not needed: explanations use XGBoost native `pred_contribs`.
  Pickled models must be loaded with the same library versions. `requirements.txt` stays
  as is (pinning it is #9).
- **xgboost-cpu:** the image installs `xgboost-cpu==3.2.0` (same version, no CUDA
  libraries): image ~800 MB instead of ~1.9 GB. The models are CPU models.
- **Base image:** `python:3.10-slim` (matches `metadata.json` `python: 3.10.2`).
  Add `libgomp1` if xgboost needs it. Non-root user. `PYTHONPATH=/app/src:/app`
  (same as `pyproject.toml` `pythonpath`).
- **Whitelist `.dockerignore`:** ignore everything (`*`), then re-include `app/`, `src/`,
  `models/`, `data_snapshots/experiment_2_snapshot.csv`, `requirements-app.txt`.
  Also exclude `**/__pycache__`, `models/.staging/`, `data_snapshots/uploaded_*.csv`.
  This keeps `*.db`, `results/`, logs, exports, `data/`, `thesis/` and `venv/` out by
  construction.
- **Retrain in Docker:** `/retrain` writes to `models/`, `data_snapshots/` and
  `results/backups/` (`app/main.py:27-29`). Use a named volume for `models/` so retrained
  models survive restarts. On an empty named volume Docker copies the image's `models/`
  in on first start. Backups and uploads stay inside the container (documented).
- **Compose:** one service `app`, `build: .`, port `8000:8000`, healthcheck on
  `GET /health`, `restart: unless-stopped`. CMD:
  `uvicorn app.main:app --host 0.0.0.0 --port 8000` (no `--reload`).
- **Small footprint against PR #39 (#26):** no changes to `app/` or `src/`, and no
  changes to `app/README.md` until #26 is merged. README edits are limited to new
  sections (Docker, Limits) plus link lines. Screenshots are the last step, after #26
  and #28 are merged.
- **New files:** `Dockerfile`, `.dockerignore`, `compose.yaml`, `requirements-app.txt`,
  `tests/test_docker.py`, `docs/screenshots/*.png`. **Edited:** `README.md`.

## Steps
- [x] 1. Add `requirements-app.txt` with pinned runtime packages. Check: the image
  built from it serves `/health`, `/predict`, `/compare` and `/retrain` (steps 5-6).
- [x] 2. Add `.dockerignore` (whitelist as above). Check: `docker build` context size
  is small (a few MB) in the build output.
- [x] 3. Add `Dockerfile` (`python:3.10-slim`, install `requirements-app.txt`, copy the
  whitelisted dirs, non-root user, `EXPOSE 8000`, `PYTHONPATH`, uvicorn CMD). Check:
  `docker build -t llm-resource-predictor .` succeeds.
- [x] 4. Verify image contents. Check:
  `docker run --rm llm-resource-predictor sh -c "find / -name '*.db' -o -path '*results*' -o -name '*.log' 2>/dev/null"`
  prints nothing from `/app`.
- [x] 5. Add `compose.yaml` (service, port, healthcheck, named volume `models`). Check:
  `docker compose up -d`, `curl http://127.0.0.1:8000/health` returns
  `models_loaded: true`, the page opens at http://127.0.0.1:8000/, a prediction works,
  `docker compose ps` shows `healthy`.
- [x] 6. Check retrain in the container: `curl.exe -X POST http://127.0.0.1:8000/retrain`
  returns 200; after `docker compose restart` `/meta` shows the new training info.
  `docker compose down -v` resets to the image models.
- [x] 7. Add `tests/test_docker.py` (no Docker needed): parse `.dockerignore` and assert
  `*.db`, `results/`, `data/`, `*.log`, `results/exports/` are excluded and
  `models/`, `src/`, `app/` are included; assert pins in `requirements-app.txt` match
  `models/metadata.json` versions. Check: `pytest tests/test_docker.py`.
- [x] 8. README: add "Run with Docker" near the top (`docker compose up --build`, URL,
  `/docs`, stop/reset, volume note), "Retraining" pointer to the existing section and
  `POST /retrain`, and "Validity limits" summary from `docs/design.md` section 7
  (measured models only, one laptop, CPU mean as range only, GPU memory almost constant,
  `num_ctx` 512 excluded). Update "Project Structure" with the new files. Check:
  links resolve; no calendar dates.
- [ ] 9. **Last, after #26 (PR #39, merged) and #28 are merged:** rebase on `origin/main`, take
  screenshots of Calculator (with SHAP), Compare, Recommend and About in uk and one in en,
  from the Docker-run app. Save to `docs/screenshots/` (PNG, width ~1280, each < 300 KB),
  embed in README. Update `app/README.md` with a one-line Docker pointer if still useful.
  Check: images render on the GitHub PR page.

## Verification
- `venv\Scripts\python.exe -m pytest` (whole suite, including `tests/test_docker.py`).
- `docker compose up --build`: `/health` healthy, page opens, predict works, retrain works.
- Step 4 command shows no `*.db`, logs or exports in the image.
- Ruff is not configured in the repo; skip.

## Open questions
- Should #30 also cover #9 (README and repository polish)? - **No.** #9 is broader:
  archive unused scripts, pin `requirements.txt` (the full research environment), DB
  schema and experiment docs, thesis figures check. #30 covers only the app-facing part
  of the README (Docker run, retrain, limits, screenshots) and pins only the new
  `requirements-app.txt`. Leave #9 open; link it from the PR as related, and note there
  that the README app/Docker sections are done.
- Persist retrained models across restarts? - **Yes**, named volume for `models/` only;
  backups and uploaded snapshots are ephemeral in the container.
- Publish the image to a registry (GHCR)? - **No**, local build only (design: no cloud
  deployment).
- Leave out `shap` from the image? - **Yes**; no runtime module imports it (only
  `src/shap_exp2.py`). If a test or import fails without it, add it back.
- Retrain in the container takes about 15 minutes (4 targets, grouped CV). `/retrain`
  returned 200, the new models were written to the volume and loaded after
  `docker compose restart`.
