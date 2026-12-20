from __future__ import annotations

from typing import Any

import numpy as np

from geostats.stats.forecast_features import Floats

Model = dict[str, Any]


def predict(model: Model, rows: Floats) -> Floats:
    """Predicted rating change for each feature row.

    Missing values take the stored medians in a ridge model and their own branch in a tree.
    """
    if model["kind"] == "ridge":
        filled = np.where(np.isnan(rows), np.asarray(model["medians"]), rows)
        scaled = (filled - np.asarray(model["mean"])) / np.asarray(model["scale"])
        linear: Floats = scaled @ np.asarray(model["coef"]) + model["intercept"]
        return linear
    total = np.full(rows.shape[0], model["init"], dtype=np.float64)
    every = np.arange(rows.shape[0])
    for tree in model["trees"]:
        feature = np.asarray(tree["feature"])
        threshold = np.asarray(tree["threshold"])
        missing_left = np.asarray(tree["missing_left"])
        left = np.asarray(tree["left"])
        right = np.asarray(tree["right"])
        node = np.zeros(rows.shape[0], dtype=np.int64)
        while True:
            inner = left[node] >= 0
            if not inner.any():
                break
            value = rows[every, feature[node]]
            go_left = np.where(np.isnan(value), missing_left[node], value <= threshold[node])
            node = np.where(inner, np.where(go_left, left[node], right[node]), node)
        total += np.asarray(tree["value"])[node]
    return total
