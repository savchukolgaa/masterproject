"""GET /compare and POST /recommend. Measured snapshot values only, no model logic here.

Kept apart from app/main.py; it only reshapes `predictor.compare` / `predictor.recommend`.
"""

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from predictor import compare, recommend

router = APIRouter(tags=["comparison"])

EXAMPLE_RECOMMEND = {"max_ram_mb": 4000, "max_time_s": 60, "min_strict_success": 0.8,
                     "task_type": None}
INVALID = {422: {"description": "Invalid constraint or unknown task_type"}}


class Stat(BaseModel):
    median: float
    p90: float


class CompareRow(BaseModel):
    model: str
    model_size_b: float
    n: int
    strict_success: float
    time_s: Stat
    ram_mb: Stat
    gpu_mem_mb: Stat
    cpu_mean: Stat
    success_per_s: float


class CompareResponse(BaseModel):
    source: str
    task_type: str | None
    models: list[CompareRow]


class RecommendRequest(BaseModel):
    """All constraints are optional; none given ranks every measured model."""

    model_config = ConfigDict(extra="forbid",
                              json_schema_extra={"examples": [EXAMPLE_RECOMMEND]})

    max_ram_mb: StrictFloat | StrictInt | None = None
    max_time_s: StrictFloat | StrictInt | None = None
    min_strict_success: StrictFloat | StrictInt | None = None
    task_type: StrictStr | None = None


class Excluded(BaseModel):
    model: str
    failed: list[str]  # names of the constraints the model did not meet


class RecommendResponse(BaseModel):
    source: str
    constraints: dict
    recommended: list[CompareRow]  # best first; empty when nothing fits
    excluded: list[Excluded]


@router.get("/compare", response_model=CompareResponse, responses=INVALID)
def compare_endpoint(request: Request,
                     task_type: str | None = Query(None, description="Only this task type")
                     ) -> CompareResponse:
    """Per-model table from the measured snapshot, best success per second first."""
    rows = compare(request.app.state.store, task_type)
    return CompareResponse(source="snapshot", task_type=task_type, models=rows)


@router.post("/recommend", response_model=RecommendResponse, responses=INVALID)
def recommend_endpoint(body: RecommendRequest, request: Request) -> RecommendResponse:
    """Models meeting the constraints (RAM and time at p90), ranked by success per second."""
    result = recommend(request.app.state.store, **body.model_dump())
    return RecommendResponse(source="snapshot", **result)
