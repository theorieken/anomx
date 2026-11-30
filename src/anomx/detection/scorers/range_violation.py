"""Magnitude of deviation beyond an operating envelope."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pandas as pd

from anomx._shared import ensure_dataframe
from anomx.detection.base.scorers import DirectDataScorer


class RangeViolationScorer(DirectDataScorer):
    """Distance outside a closed reference range, in the signal's original units."""

    component_key = "range_violation"
    component_name = "Range Violation Scorer"
    component_default_config = {"source_column": "model_score", "lower": 0.0, "upper": 1.0}
    component_config_schema = {
        "source_column": {"type": "string"},
        "lower": {"type": "number"},
        "upper": {"type": "number"},
    }

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = {**self.component_default_config, **(config or {})}
        self.lower = float(self.config["lower"])
        self.upper = float(self.config["upper"])
        if not (
            math.isfinite(self.lower) and math.isfinite(self.upper) and self.lower <= self.upper
        ):
            raise ValueError("Provide finite ordered reference bounds.")

    def score_value(self, value: float) -> float:
        """Score a single finite observation without retaining it."""
        if not math.isfinite(value):
            raise ValueError("The observation must be finite.")
        return max(self.lower - value, value - self.upper, 0.0)

    def score(self, data: object) -> pd.DataFrame:
        frame = ensure_dataframe(data).copy()
        frame["range_violation"] = (
            frame[str(self.config["source_column"])].astype(float).map(self.score_value)
        )
        return frame
