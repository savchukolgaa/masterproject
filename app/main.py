"""FastAPI service over the predictor module. No model logic here (docs/design.md).

Run: uvicorn app.main:app --reload   (page: http://127.0.0.1:8000/, API: /docs)
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import HealthResponse, MetaResponse, PredictRequest, PredictResponse
from predictor import InvalidInput, ModelStore, load_store, predict
from predictor.predict import UNITS
from predictor.store import DEFAULT_MODELS_DIR

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once; fail at startup if models are missing (no half-working service).
    app.state.store = load_store(os.environ.get("MODELS_DIR", DEFAULT_MODELS_DIR))
    yield


app = FastAPI(
    title="LLM agent resource predictor",
    description="Predicts time, RAM, GPU memory and CPU of a local Ollama agent run "
                "for configurations inside the training ranges.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_store(request: Request) -> ModelStore:
    return request.app.state.store


@app.exception_handler(InvalidInput)
async def invalid_input_handler(request: Request, exc: InvalidInput) -> JSONResponse:
    """Same shape as FastAPI's own validation errors, so clients handle one format."""
    detail = [{"loc": ["body", e["field"]] if e["field"] else ["body"],
               "msg": e["message"], "type": e["code"]} for e in exc.errors]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health", response_model=HealthResponse)
def health(store: ModelStore = Depends(get_store)) -> HealthResponse:
    return HealthResponse(status="ok", models_loaded=bool(store.models),
                          targets=list(store.models))


@app.get("/meta", response_model=MetaResponse)
def meta(store: ModelStore = Depends(get_store)) -> MetaResponse:
    md = store.metadata
    targets = {
        name: {"algorithm": info["algorithm"], "unit": UNITS.get(name, ""),
               "range_only": bool(info.get("range_only", False)),
               "r2": info["cv"]["r2"], "mae": info["cv"]["mae"], "rmse": info["cv"]["rmse"]}
        for name, info in md["targets"].items()
    }
    return MetaResponse(
        models=md["training_ranges"]["model"]["values"],
        features=md["features"],
        training_ranges=md["training_ranges"],
        targets=targets,
        snapshot={k: md["snapshot"][k]
                  for k in ("file", "rows_used", "groups_used", "excluded_num_ctx")},
        versions=md["versions"],
    )


@app.post("/predict", response_model=PredictResponse,
          responses={422: {"description": "Invalid input or outside the training ranges"}})
def predict_endpoint(request: PredictRequest,
                     store: ModelStore = Depends(get_store)) -> PredictResponse:
    return PredictResponse(**predict(store, request.to_config()).to_dict())


# Web page (static HTML + JS, uk/en). It only renders /meta and /predict.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
