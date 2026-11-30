"""Save as main.py beside training.py and select a compute target."""

from training import run

result = run(inputs, work)  # noqa: F821
work.log("Forecast evaluation finished", metrics=result["metrics"])  # noqa: F821
