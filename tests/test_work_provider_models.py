from __future__ import annotations

import base64

import pytest

from anomx import WorkContext


def test_provider_inference_transfers_files_and_returns_host_results(tmp_path):
    source = tmp_path / "series.csv"
    source.write_text("1\n2\n3\n")
    calls = []

    def submit(**kwargs):
        calls.append(kwargs)
        return {"receipt": "receipt-1", "job_id": "42"}

    result = {"artifacts": [{"file": "file-1"}], "outputs": {"forecast.npy": [4, 5]}}
    work = WorkContext({
        "submit_provider_model": submit,
        "provider_model_status": lambda **kwargs: {"state": "COMPLETED", "completed": True},
        "provider_model_results": lambda **kwargs: result,
    })
    assert work.infer_model("model-1", {"horizon": 2}, files={"time_series": source}) == result
    values = calls[0]["inputs"]
    assert values["horizon"] == 2
    assert values["time_series"][0]["filename"] == "series.csv"
    assert base64.b64decode(values["time_series"][0]["content_base64"]) == source.read_bytes()
    assert calls[0]["request_id"]


def test_provider_failure_never_downloads_results():
    def unexpected(**kwargs):
        pytest.fail("Failed inference must not download outputs")

    work = WorkContext({
        "submit_provider_model": lambda **kwargs: {"receipt": "receipt-1", "job_id": "42"},
        "provider_model_status": lambda **kwargs: {"state": "OUT_OF_MEMORY", "failed": True},
        "provider_model_results": unexpected,
    })
    with pytest.raises(RuntimeError, match="OUT_OF_MEMORY"):
        work.infer_model("model-1")


def test_missing_provider_host_fails_explicitly():
    with pytest.raises(RuntimeError, match="submit_provider_model"):
        WorkContext().infer_model("model-1")


def test_duplicate_file_field_rejected_before_submission(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        WorkContext().infer_model(
            "model-1", {"context": {"file": "file-1"}}, files={"context": tmp_path / "data.csv"},
        )


def test_cancellation_between_status_polls(monkeypatch):
    from anomx.execution.work import provider_models

    checked = 0
    def check():
        nonlocal checked
        checked += 1
        if checked == 3:
            raise RuntimeError("cancelled")

    monkeypatch.setattr(provider_models.time, "sleep", lambda seconds: None)
    work = WorkContext({
        "check_cancelled": check,
        "submit_provider_model": lambda **kwargs: {"receipt": "receipt-1"},
        "provider_model_status": lambda **kwargs: {"state": "PENDING"},
    })
    with pytest.raises(RuntimeError, match="cancelled"):
        work.infer_model("model-1")


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), 86401])
def test_invalid_timeout_never_submits(timeout):
    with pytest.raises(ValueError, match="timeout"):
        WorkContext().infer_model("model-1", timeout_seconds=timeout)
