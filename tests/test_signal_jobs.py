import json

import pandas as pd
import pytest

import anomx
from anomx.execution.work import EmailMessage, WorkContext


def test_listener_closes_and_preserves_samples_with_equal_timestamps():
    calls = []

    def stream(*, action, channel, **kwargs):
        calls.append(action)
        if action == "open":
            return {"listener": "lease", "channel": channel}
        return {"timestamp": "2026-01-01T00:00:00Z", "channel": channel, "value": len(calls)}

    listener = WorkContext(callbacks={"signal_stream": stream}).listen("signal")
    assert next(listener).value == 2
    assert next(listener).value == 3
    listener.close()
    assert calls == ["open", "next", "next", "close"]


def test_job_actions_require_host_and_pass_scope_as_arguments():
    received = []
    work = WorkContext(callbacks={"send_email": lambda **kwargs: received.append(kwargs)})
    work.send_email(
        EmailMessage("ops@example.org", "Alert", "Check the sensor"), delivery_key="event-1"
    )
    assert received == [
        {
            "recipient": "ops@example.org",
            "subject": "Alert",
            "body": "Check the sensor",
            "delivery_key": "event-1",
        }
    ]
    with pytest.raises(RuntimeError, match="publish_channel"):
        work.publish_channel("score", 10)


def test_file_and_metric_commit_at_the_same_offline_step(tmp_path):
    image = tmp_path / "plot.png"
    image.write_bytes(b"image bytes")
    with anomx.init(project="offline", directory=tmp_path) as run:
        anomx.log_file("plot", image, step=7, commit=False)
        run.log("loss", 0.2, step=7)
    image.unlink()
    row = json.loads((tmp_path / f"{run.id}.jsonl").read_text().splitlines()[1])
    assert row["step"] == 7 and row["values"]["loss"] == 0.2
    from pathlib import Path

    assert Path(row["values"]["plot"]["path"]).read_bytes() == b"image bytes"


def test_hysteresis_and_range_score_agree_across_batches():
    frame = pd.DataFrame({"pressure": [0, 10, 9, 8, -2]}, index=[10, 11, 12, 13, 14])
    scored = anomx.RangeViolationScorer(
        {"lower": 0, "upper": 7, "source_column": "pressure"}
    ).score(frame)
    gate = anomx.HysteresisDetector({"source_column": "range_violation", "high": 3, "low": 1})
    first = gate.detect(scored.iloc[:2])
    with pytest.raises(ValueError):
        gate.update(float("nan"))
    second = gate.detect(scored.iloc[2:])
    assert pd.concat([first, second])["is_anomaly"].to_dict() == {
        10: False,
        11: True,
        12: True,
        13: False,
        14: False,
    }


def test_median_forecast_is_fitted_per_component():
    series = anomx.TimeSeries.from_values([[1, 2], [2, 6], [100, 8]])
    forecast = anomx.NaiveMedian().fit(series).predict(2)
    assert forecast.values().tolist() == [[2, 6], [2, 6]]


def test_object_name_is_forwarded_to_the_host():
    work = WorkContext(callbacks={"create_object": lambda **arguments: arguments["name"]})
    assert work.create_object("page", "Shift notes", key="shift") == "Shift notes"


@pytest.mark.parametrize(
    "prefix, path", [("/api", "/channels/publish"), ("/api/v1", "/data/channels/publish")]
)
def test_standalone_channel_uses_the_configured_api_prefix(prefix, path):
    from unittest.mock import Mock

    from anomx.integrations.platform import publish_channel

    client = Mock(url="https://example.org" + prefix)
    client.post.return_value = {"channel": "data_channel-123"}
    observed = "2026-11-30T12:00:00Z"
    assert (
        publish_channel("forecast", [1, 2], timestamp=observed, unit="V", client=client)
        == "data_channel-123"
    )
    client.post.assert_called_once_with(
        path, {"key": "forecast", "value": [1, 2], "timestamp": observed, "unit": "V"}
    )


def test_standalone_platform_upload_precedes_committed_step(tmp_path):
    from unittest.mock import Mock

    from anomx.integrations.platform.tracking import PlatformBackend

    client = Mock()
    client.post.return_value = {"file": "core_file-123"}
    image = tmp_path / "image.png"
    image.write_bytes(b"abc")
    with anomx.init(project="experiment", backend=PlatformBackend(client)) as run:
        run.log_file("image", image, step=3)
    start, upload, event, finish = [call.args for call in client.post.call_args_list]
    assert start[0] == "/runs/start"
    assert upload[0] == f"/runs/{run.id}/artifacts" and upload[1]["artifact_base64"] == "YWJj"
    assert event[1]["step"] == 3 and event[1]["values"] == {"image": {"file": "core_file-123"}}
    assert finish[1]["kind"] == "finish"


def test_mount_tool_uses_checked_native_command(tmp_path):
    from unittest.mock import Mock, patch

    from anomx.agent.tools.mount_job_workspace import MountJobWorkspaceTool

    context = Mock()
    context.json_result.side_effect = json.dumps
    job = "04801ec2-1f94-4744-9713-a888610db49a"
    with patch(
        "anomx.agent.tools.mount_job_workspace.CliCommandTool.execute", return_value="mounted"
    ) as execute:
        tool = MountJobWorkspaceTool()
        assert "error" in tool.execute({"job": job, "checkout": "../outside"}, context)
        execute.assert_not_called()
        assert tool.execute({"job": job, "checkout": "sensor"}, context) == "mounted"
        assert (
            execute.call_args.args[0]["command"]
            == f"python -I -m anomx.integrations.workspaces mount jobs_job-{job} work/sensor"
        )


def test_disconnect_preserves_the_original_listener_error():
    def stream(*, action, **kwargs):
        if action == "open":
            return {"listener": "lease", "channel": "sensor"}
        if action == "next":
            raise RuntimeError("source failed")
        raise RuntimeError("close failed")

    with pytest.raises(RuntimeError, match="source failed"):
        next(WorkContext(callbacks={"signal_stream": stream}).listen("sensor"))


def test_new_checkout_is_not_exposed_until_all_entries_are_written(tmp_path):
    from unittest.mock import Mock, patch

    from anomx.integrations.workspaces import mount

    target = tmp_path / "job"
    client = Mock(url="https://example.org/api")
    client.request.return_value = {"revision": 1, "entrypoint": "main.py", "files": {"main.py": ""}}
    with (
        patch("pathlib.Path.open", side_effect=OSError("storage unavailable")),
        pytest.raises(OSError, match="storage unavailable"),
    ):
        mount("jobs_job-04801ec2-1f94-4744-9713-a888610db49a", target, client=client)
    assert list(tmp_path.iterdir()) == []
