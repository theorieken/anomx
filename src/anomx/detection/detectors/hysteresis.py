"""Two-threshold decisions for ordered samples and live signals."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pandas as pd

from anomx._shared import ensure_dataframe
from anomx.detection.base.detectors import StaticThresholdDetector


class HysteresisDetector(StaticThresholdDetector):
    """Enter at or above the high threshold and clear at or below the low threshold.

    Use one instance per signal. Repeated calls to update or detect continue
    from the previous observation. Reset before processing an independent series.
    """

    component_key = "hysteresis"
    component_name = "Hysteresis Detector"
    component_default_config = {"source_column": "zscore", "high": 3.0, "low": 2.0}
    component_config_schema = {
        "source_column": {"type": "string"},
        "high": {"type": "number"},
        "low": {"type": "number"},
    }

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = {**self.component_default_config, **(config or {})}
        self.low = float(self.config["low"])
        self.high = float(self.config["high"])
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.low < self.high):
            raise ValueError(
                "The low threshold must be finite and below the finite high threshold."
            )
        self.active = False

    def reset(self) -> None:
        """Clear state between independent streams."""
        self.active = False

    def update(self, value: float) -> bool:
        """Consume one finite observation and return its current alarm state."""
        if not math.isfinite(value):
            raise ValueError("The observation must be finite.")
        self.active = value > self.low if self.active else value >= self.high
        return self.active

    def detect(self, predictions: object) -> pd.DataFrame:
        frame = ensure_dataframe(predictions).copy()
        values = frame[str(self.config["source_column"])].astype(float)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("All observations must be finite.")
        frame["is_anomaly"] = pd.Series(
            (self.update(value) for value in values), index=frame.index, dtype=bool
        )
        frame["severity"] = values
        return frame
