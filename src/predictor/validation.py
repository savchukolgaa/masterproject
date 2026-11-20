"""Input checks against the training ranges stored in metadata.json.

Errors reject the input (no prediction). Warnings keep the prediction but flag it.
Each issue is a dict with a stable `code` (for UI translation), `field` and an English
`message`.
"""

from typing import Mapping

INPUT_FIELDS = ["model", "task_type", "prompt_length", "num_ctx", "concurrent_requests",
                "cold_start"]
CATEGORICAL_FIELDS = ["model", "task_type", "prompt_length"]
NUMERIC_FIELDS = ["num_ctx", "concurrent_requests", "cold_start"]


def issue(code: str, field: str | None, message: str) -> dict:
    return {"code": code, "field": field, "message": message}


def _is_int(value, field: str) -> bool:
    if isinstance(value, bool):
        return field == "cold_start"
    return isinstance(value, int)


def validate(config: Mapping, metadata: dict) -> tuple[list[dict], list[dict]]:
    """Return (errors, warnings) for one configuration."""
    errors: list[dict] = []
    warnings: list[dict] = []
    ranges = metadata["training_ranges"]

    for field in INPUT_FIELDS:
        if field not in config or config[field] is None:
            errors.append(issue("missing", field, f"{field} is required"))
    extra = sorted(set(config) - set(INPUT_FIELDS))
    for field in extra:
        errors.append(issue("unknown_field", field, f"{field} is not an input feature"))

    for field in CATEGORICAL_FIELDS:
        value = config.get(field)
        if value is None:
            continue
        if not isinstance(value, str):
            errors.append(issue("wrong_type", field, f"{field} must be a string"))
        elif value not in ranges[field]["values"]:
            code = "unseen_model" if field == "model" else "unknown_value"
            errors.append(issue(code, field,
                                f"{field}={value!r} is not in the training data "
                                f"({', '.join(ranges[field]['values'])}); "
                                "predictions do not transfer to unseen values"))

    excluded = metadata["snapshot"].get("excluded_num_ctx", [])
    for field in NUMERIC_FIELDS:
        value = config.get(field)
        if value is None:
            continue
        if not _is_int(value, field):
            errors.append(issue("wrong_type", field, f"{field} must be an integer"))
            continue
        value = int(value)
        lo, hi = ranges[field]["min"], ranges[field]["max"]
        if field == "num_ctx" and value in excluded:
            errors.append(issue("excluded_value", field,
                                f"num_ctx={value} is excluded (Ollama truncates the prompt)"))
        elif not lo <= value <= hi:
            errors.append(issue("out_of_range", field,
                                f"{field}={value} is outside the training range [{lo}, {hi}]"))
        elif value not in ranges[field]["values"]:
            warnings.append(issue("interpolated", field,
                                  f"{field}={value} was not measured; the value is "
                                  "interpolated between measured points"))
    return errors, warnings
