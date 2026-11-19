# Project rules

Master's thesis: predicting CPU, RAM and GPU use of a local LLM agent (Ollama) with small ML models.

- **Language:** write answers and docs in the language the user writes in.
- **Dates:** never put calendar dates in docs or issues. Use stage names and their order.
- **Numbers:** never invent them. If a value is not known, write "unknown" in English docs
  and "уточнити" in Ukrainian docs.
- **Never commit data:**
  - `*.db`, `data/`, `results/*.csv`;
  - `results/exports/`, `results/logs/`, `results/backups/`;
  - `masterprosses.md`, `requirements_documents/`.
- **Commits:** commit only code, figures and docs. Commit and push only when asked.
- **Runs:** never start Ollama collection runs (`collect*.py`, `start_*.bat`,
  `start_collection.ps1`) without asking. Ask before pulling models.
- **Output:** keep outputs short.
- **gh:** if gh is not authenticated, tell the user what is missing. Do not change
  credentials or settings.
- **Workflow:** for feature work use `/gh-flow <task>`.
