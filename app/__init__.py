"""FastAPI app over the predictor module (src/predictor)."""

import sys
from pathlib import Path

# The predictor package lives in src/; make `uvicorn app.main:app` work from the repo root.
_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
