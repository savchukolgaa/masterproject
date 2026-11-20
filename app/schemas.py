"""Request and response schemas of the API.

Pydantic checks only types, required and unknown fields. Allowed values and ranges come
from models/metadata.json through `predictor.validate` (single source of truth).
"""

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

EXAMPLE_REQUEST = {
    "model": "granite4.1:8b",
    "task_type": "b_one_tool",
    "prompt_length": "medium",
    "num_ctx": 2048,
    "concurrent_requests": 1,
    "cold_start": 0,
}


class PredictRequest(BaseModel):
    """One agent configuration. `model_size_b` is derived from `model`, not accepted."""

    model_config = ConfigDict(extra="forbid",
                              json_schema_extra={"examples": [EXAMPLE_REQUEST]})

    model: StrictStr
    task_type: StrictStr
    prompt_length: StrictStr
    num_ctx: StrictInt
    concurrent_requests: StrictInt
    cold_start: StrictBool | StrictInt  # true/false or 0/1; range checked by the predictor

    def to_config(self) -> dict:
        data = self.model_dump()
        data["cold_start"] = int(data["cold_start"])
        return data


class Issue(BaseModel):
    """A warning with a stable code (for UI translation) and an English message."""

    code: str
    field: str | None
    message: str


class FeatureContributionOut(BaseModel):
    feature: str
    value: StrictStr | StrictInt | float  # input value of the feature
    contribution: float  # SHAP value in the target unit


class ExplanationOut(BaseModel):
    """TreeSHAP: base_value + sum(contributions) == value. Sorted by |contribution|."""

    base_value: float
    features: list[FeatureContributionOut]


class TargetOut(BaseModel):
    value: float | None  # None for range-only targets (cpu_mean)
    low: float
    high: float
    unit: str
    range_only: bool
    r2: float
    mae: float
    explanation: ExplanationOut | None = None  # None for range-only targets


class StrictSuccessOut(BaseModel):
    rate: float
    n: int


class PredictResponse(BaseModel):
    targets: dict[str, TargetOut]
    strict_success: StrictSuccessOut | None
    warnings: list[Issue]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    targets: list[str]


class TargetMeta(BaseModel):
    algorithm: str
    unit: str
    range_only: bool
    r2: float
    mae: float
    rmse: float


class SnapshotMeta(BaseModel):
    file: str
    rows_used: int
    groups_used: int
    excluded_num_ctx: list[int]


class MetaResponse(BaseModel):
    models: list[str]
    features: dict
    training_ranges: dict
    targets: dict[str, TargetMeta]
    snapshot: SnapshotMeta
    versions: dict[str, str]


class RetrainMetrics(BaseModel):
    algorithm: str
    r2: float
    mae: float
    rmse: float
    n_rows: int
    range_only: bool


class RetrainResponse(BaseModel):
    source: str  # "snapshot" (committed snapshot) or "upload"
    snapshot: SnapshotMeta
    previous: dict[str, RetrainMetrics] | None  # metrics of the replaced models
    new: dict[str, RetrainMetrics]
