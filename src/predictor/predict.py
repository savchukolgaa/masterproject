"""Predictions with error bands, SHAP explanations, strict-success estimate and warnings.

Explanations use XGBoost's native TreeSHAP (see `predictor.explain`). Range-only targets
get none, because base value + contributions would reveal the hidden value.
"""

from dataclasses import asdict, dataclass, field
from typing import Mapping

import pandas as pd

from predictor.explain import Explanation, explain_target
from predictor.store import ModelStore
from predictor.validation import INPUT_FIELDS, issue, validate

UNITS = {"total_time_s": "s", "ollama_ram_peak_mb": "MB", "gpu_mem_peak_mb": "MB",
         "cpu_mean": "%"}
LOW_SUCCESS_N = 30  # fewer measured runs than this -> warn that the rate is uncertain


@dataclass(frozen=True)
class Config:
    model: str
    task_type: str
    prompt_length: str
    num_ctx: int
    concurrent_requests: int
    cold_start: int


@dataclass
class TargetPrediction:
    value: float | None  # None for range-only targets (cpu_mean)
    low: float
    high: float
    unit: str
    range_only: bool
    r2: float
    mae: float
    # TreeSHAP contributions; None for range-only targets (they would reveal the value)
    # and for models without native TreeSHAP
    explanation: Explanation | None = None


@dataclass
class StrictSuccess:
    rate: float
    n: int


@dataclass
class Prediction:
    targets: dict[str, TargetPrediction]
    strict_success: StrictSuccess | None
    warnings: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class InvalidInput(ValueError):
    """The configuration is outside what the models were trained on."""

    def __init__(self, errors: list[dict]):
        super().__init__("; ".join(e["message"] for e in errors))
        self.errors = errors


def _as_mapping(config) -> dict:
    if isinstance(config, Config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise InvalidInput([issue("wrong_type", None, "config must be a Config or a mapping")])


def feature_row(config: Mapping, metadata: dict) -> pd.DataFrame:
    """One-row frame in the training feature order; model_size_b comes from metadata."""
    features = metadata["features"]
    row = {name: config[name] for name in INPUT_FIELDS}
    row["cold_start"] = int(row["cold_start"])
    row["model_size_b"] = features["model_size_b"][row["model"]]
    columns = features["categorical"] + features["numeric"]
    return pd.DataFrame([row], columns=columns)


def predict(store: ModelStore, config) -> Prediction:
    """Predict all targets for one configuration. Raises InvalidInput on rejected input."""
    config = _as_mapping(config)
    metadata = store.metadata
    errors, warnings = validate(config, metadata)
    if errors:
        raise InvalidInput(errors)

    X = feature_row(config, metadata)
    targets = {}
    for name, model in store.models.items():
        info = metadata["targets"][name]
        value = float(model.predict(X)[0])
        mae = float(info["cv"]["mae"])
        range_only = bool(info.get("range_only", False))
        explanation = None if range_only else explain_target(model, X, metadata)
        targets[name] = TargetPrediction(
            value=None if range_only else value,
            low=max(0.0, value - mae), high=value + mae,
            unit=UNITS.get(name, ""), range_only=range_only,
            r2=float(info["cv"]["r2"]), mae=mae, explanation=explanation)
        if explanation is None and not range_only:
            warnings.append(issue("no_explanation", name,
                                  f"no feature contributions for {name}: its model "
                                  f"({info['algorithm']}) has no native TreeSHAP"))
        if range_only:
            warnings.append(issue("range_only", name,
                                  f"{name} is not predictable before a run "
                                  f"(R2 {info['cv']['r2']:.2f}); only a range is shown"))
    if "gpu_mem_peak_mb" in targets:
        warnings.append(issue("near_constant", "gpu_mem_peak_mb",
                              "GPU memory is almost constant in the data; its high R2 "
                              "carries little information"))

    success = store.success
    match = success[(success["model"] == config["model"])
                    & (success["task_type"] == config["task_type"])]
    strict = None
    if match.empty:
        warnings.append(issue("no_success_data", "strict_success",
                              "no measured strict-success rate for this model and task type"))
    else:
        strict = StrictSuccess(rate=float(match["rate"].iloc[0]), n=int(match["n"].iloc[0]))
        if strict.n < LOW_SUCCESS_N:
            warnings.append(issue("few_runs", "strict_success",
                                  f"strict-success rate is based on only {strict.n} runs"))
    return Prediction(targets=targets, strict_success=strict, warnings=warnings)
