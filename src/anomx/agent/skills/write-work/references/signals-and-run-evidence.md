# Signal-driven jobs and run evidence

A job can own DAQ sections, compute configurations, or both. Each compute configuration selects its own entrypoint, arguments, schedule, target and timeout in the shared workspace. A monitoring configuration can listen while a separate DAQ section waits disabled. Prepare the job inactive during authoring. Resolve the real input channel and DAQ work references, thresholds, units, and desired switching behavior from the user's task. Start the schedule only when execution was requested.

## React to a signal

This entrypoint expects a numeric input channel and a DAQ section in this job. Configure the section disabled initially, then activate the parent job when the user wants ongoing operation. The job manager starts enabled sections of an active job. Changing a channel binding in a disabled section only prepares its desired state.

```python
from contextlib import closing

import anomx
from anomx.execution import EmailMessage

gate = anomx.HysteresisDetector({"high": inputs["high"], "low": inputs["low"]})
event = None
with closing(work.listen(inputs["signal"], duration=inputs["watch_seconds"])) as stream:
    for sample in stream:
        value = float(sample.value)
        was_active = gate.active
        active = gate.update(value)
        output = work.publish_channel("above_limit", float(active), timestamp=sample.timestamp)
        anomx.log({"observed_at": sample.timestamp, "value": value, "above_limit": active, "channel": output})
        if active == was_active:
            continue
        work.set_acquisition(inputs["section"], active)
        if active:
            event = work.create_event(
                "Operating limit exceeded", key=f"{sample.channel}:{sample.timestamp}",
                started_at=sample.timestamp, channels=[sample.channel],
                message=f"Observed {value} at {sample.timestamp}.",
            )
            work.notify("Recording started", f"Observed {value}", severity="warning")
            if inputs.get("recipient"):
                receipt = work.send_email(
                    EmailMessage(inputs["recipient"], "Operating limit exceeded", f"Event {event}"),
                    delivery_key=event,
                )
                work.log("Alert email status", status=receipt["status"], delivery_id=receipt["id"])
        elif event:
            work.update_event(event, ended_at=sample.timestamp)
            event = None
```

- The default listener uses the live channel stream and yields timestamped observations as they arrive. One live listener may be open per run. Use a context manager to close it after a break or exception. Use `interval=2.0` to poll current values every two seconds and suppress repeated source timestamps. Both modes work without first recording the signal. Live delivery uses bounded queues and the channel's live rate. Use recorded history for loss-sensitive replay.
- Set the run timeout above the listening duration. State in a Python detector lasts for that run. If a threshold episode must span restarts, design for it explicitly: persist the event reference and last processed observation, resume against recorded history, and reconcile the section state. A timeout or disconnect can leave an enabled recording section active. Choose that behavior or an explicit fixed-duration DAQ section according to the user's retention needs.
- To control one binding, call `work.set_acquisition(section_ref, enabled, channel=channel_ref)`. This changes only that section's demand; other jobs, viewers and standard acquisition can still use the same physical signal. Verify section status, channel health and bounded recorded history before reporting successful delivery.
- A published channel key belongs to the producing job. Subsequent runs using that key and unit write to the same numeric channel, visible in the owner's organization. The returned `data_channel-...` works with channel history, datasets and live app subscriptions. Choose a new key for a different physical quantity. Reuse the observation timestamp on retry; the storage key is channel plus timestamp, and live subscribers can see repeats.
- Use `work.finding` for independent findings or `work.create_event(..., key=...)` for one event per logical episode. The host attaches job/run provenance. `update_event` edits the end time or description of an event produced by this job, subject to event permissions. Review and classification use the existing event workflow.
- `work.create_object("page", name, key=..., description=...)` creates a document page. Use `"folder"` for a folder. The key is stable for the job and kind. For a run-specific object, include `work.run_id` in the key.
- Email uses the job owner's platform sender, with the account's email permission enforced for autonomous agents. Reuse the delivery key and contents for retries. A receipt of `sending` or `uncertain` needs investigation. Only `sent` confirms SMTP acceptance.

## Publish from an external Python process

With an authenticated DAQ Management account and `ANOMX_URL` and `ANOMX_TOKEN` configured, call `from anomx.integrations.platform import publish_channel`, then `publish_channel("model_output", [0.1, 0.2], timestamp=observed_at, unit="V")`. This namespace belongs to the account within its organization. Use `work.publish_channel` in a job to retain job and run provenance. Both accept finite scalars or numeric vectors of up to 16,384 elements. Keep a channel's shape and unit stable. History stores the complete waveform; the live display stream can downsample it.

## Record evidence at one step

```python
import anomx

# The plot was saved by the procedure in the execution directory.
anomx.log_file("residual plot", "residuals.png", step=epoch, commit=False)
anomx.log({"loss": loss, "validation": {"window": window, "samples": count}}, step=epoch)
```

The second call commits the file descriptor, metric and structured values together. Use one increasing step stream per run. Images, tables and arbitrary regular files up to 64 MiB are stored as artifacts; history carries their references. Reusing identical file bytes and filename within a run reuses the stored artifact. Use `work.log` for progress messages. Inspect the run's Steps and Artifacts tabs or `GET /runs/<id>/history` (newest first, pass its `before` as `before_step` for the next page).

In any Python project, use the same logging calls inside `with anomx.init(project="experiment", directory=".anomx/runs"):`. The default writes a JSONL history and local file copies. For authenticated platform tracking, supply `backend=PlatformBackend()` from `anomx.integrations.platform.tracking` with `ANOMX_URL` and `ANOMX_TOKEN`. A hosted workspace already has an active run.

## Model and detector choices

Use `NaiveMedian` for a robust constant baseline, `NaiveSeasonal(K=...)` for repeating structure, or `LinearRegressionModel` for learned forecasting. Fit on chronological training data. `RangeViolationScorer({"lower": lo, "upper": hi})` measures distance outside a physical operating range in signal units; use `score_value(x)` per observation or `score(frame)` with `source_column`. `HysteresisDetector` accepts distinct enter and clear levels. Its batch and online methods share state. Use a new instance or reset between independent channels. For custom models, scorers and detectors, place ordinary importable Python classes in the shared workspace. See `train-models` for typed base classes, generic adapters and optional Torch implementations.
