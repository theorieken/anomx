"""Native detectors; Darts adapters live in anomx.integrations.darts."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "HysteresisDetector": "anomx.detection.detectors.hysteresis",
    "BaseDetector": "anomx.detection.base",
    "Detector": "anomx.detection.base.detectors",
    "GenericDetector": "anomx.detection.generic",
    "IQRDetector": "anomx.detection.detectors.timeseries",
    "QuantileDetector": "anomx.detection.detectors.timeseries",
    "QuantileThresholdDetector": "anomx.detection.detectors.quantile",
    "ThresholdDetector": "anomx.detection.detectors.threshold",
    "TimeSeriesThresholdDetector": "anomx.detection.detectors.timeseries",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:  # noqa: ANN401 - lazy public API
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
