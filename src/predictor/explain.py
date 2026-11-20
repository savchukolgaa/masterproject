"""Per-prediction explanations with XGBoost's native TreeSHAP (`pred_contribs`).

The shap library cannot read xgboost 3.x models, so the booster computes the SHAP values
itself. Contributions of one-hot columns are summed into their original feature, which
keeps the explanation exact: base_value + sum(contributions) == prediction.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FeatureContribution:
    feature: str          # original input feature, e.g. "num_ctx"
    value: str | int | float  # its input value, shown next to the bar
    contribution: float   # SHAP value in the target unit


@dataclass
class Explanation:
    base_value: float                  # expected model output (bias term)
    features: list[FeatureContribution]  # sorted by |contribution|, descending


def column_features(columns, categorical: list[str], numeric: list[str]) -> list[str]:
    """Map transformed column names (`cat__model_x`, `num__num_ctx`) to original features.

    Uses the transformer prefix, so `num__model_size_b` stays `model_size_b` and is not
    merged into `model`. Categorical names are matched longest first.
    """
    by_length = sorted(categorical, key=len, reverse=True)
    result = []
    for column in columns:
        prefix, _, name = column.partition("__")
        if prefix == "num" and name in numeric:
            result.append(name)
        elif prefix == "cat":
            match = next((c for c in by_length if name.startswith(c + "_")), None)
            if match is None:
                raise ValueError(f"cannot map column {column!r} to a categorical feature")
            result.append(match)
        else:
            raise ValueError(f"cannot map column {column!r} to an input feature")
    return result


def explain_target(pipe, X: pd.DataFrame, metadata: dict) -> Explanation | None:
    """Explain the prediction of `pipe` for the single row `X`.

    Returns None for pipelines without an XGBoost model (possible after retraining).
    """
    model = pipe[-1]
    if not hasattr(model, "get_booster"):
        return None
    import xgboost as xgb  # only needed when an XGBoost model is present

    prep = pipe[:-1]
    Xt = prep.transform(X)
    contribs = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0]
    base = float(contribs[-1])

    features = metadata["features"]
    names = column_features(prep.get_feature_names_out(), features["categorical"],
                            features["numeric"])
    totals: dict[str, float] = {}
    for name, value in zip(names, contribs[:-1]):
        totals[name] = totals.get(name, 0.0) + float(value)

    row = X.iloc[0]
    items = [FeatureContribution(feature=name, value=_plain(row[name]), contribution=total)
             for name, total in totals.items()]
    items.sort(key=lambda item: abs(item.contribution), reverse=True)
    return Explanation(base_value=base, features=items)


def _plain(value):
    """numpy scalars -> Python types (JSON-friendly)."""
    if isinstance(value, np.generic):
        return value.item()
    return value
