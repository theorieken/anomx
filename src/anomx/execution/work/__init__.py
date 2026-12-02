"""Portable interfaces between user-authored work and its execution host.

No platform, worker, or ML dependency is imported by this module. A platform
supplies callbacks; a standalone script can use the same context to collect
events locally. Compute submission and model publication require a host.
"""

from __future__ import annotations

import base64
import hashlib
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from anomx.execution.work.graph import WorkGraph, WorkStep
from anomx.execution.work.signals import EmailMessage, SignalSample

if TYPE_CHECKING:
    from anomx.integrations.darts.datasets import Dataset
    from anomx.models.onnx import ONNXModel

_active_context: ContextVar[WorkContext | None] = ContextVar("anomx_work_context", default=None)


class WorkAborted(BaseException):
    """Intentional termination of the current run, including standalone work."""


class WorkContext:
    """Host-injected logging, findings, metrics, datasets, and compute services.

    A host can supply live signal subscriptions, acquisition control, event and object
    creation, email delivery, and channel publication. Other callbacks are
    ``log``, ``notify``, ``detection``, ``metric``,
    ``artifact``, ``publish_model``, ``model_artifact``, and ``compute``. Provider inference
    uses ``submit_provider_model``, ``provider_model_status`` and ``provider_model_results``.
    Dataset callbacks
    are ``describe_dataset``, ``describe_dataset_selection``, and ``read_dataset``;
    ``dataset_cache_namespace`` optionally enables caching scoped to the host and user.
    Callbacks receive keyword
    arguments matching the public methods. They execute synchronously; ``compute`` may
    return a submission reference rather than the computation's final result.
    Local events reserve ``kind`` and ``timestamp`` for dispatch metadata;
    ``payload`` preserves all original callback arguments.
    """

    def __init__(
        self,
        callbacks: Mapping[str, Callable[..., object]] | None = None,
        data_loader: Callable[..., object] | None = None,
        *,
        inputs: Mapping[str, Any] | None = None,
        job_id: str | None = None,
        run_id: str | None = None,
        artifact_directory: str | Path | None = None,
    ) -> None:
        self.callbacks = dict(callbacks or {})
        self.data_loader = data_loader
        self.inputs = dict(inputs or {})
        self.job_id = job_id
        self.run_id = run_id
        self.artifact_directory = (
            Path(artifact_directory or Path.cwd() / ".anomx" / "artifacts").expanduser().resolve()
        )
        self.events: list[dict[str, Any]] = []

    @contextmanager
    def activate(self) -> Iterator[WorkContext]:
        """Bind this context to the current thread/async context temporarily."""
        from anomx.data.base.client import use_dataset_client
        from anomx.execution.work.data import WorkDatasetClient

        token = _active_context.set(self)
        try:
            with use_dataset_client(WorkDatasetClient(self.callbacks, self.data_loader)):
                yield self
        finally:
            _active_context.reset(token)

    def _emit(self, event_kind: str, /, **payload: object) -> object:
        callback = self.callbacks.get(event_kind)
        if callback is not None:
            result = callback(**payload)
        elif event_kind in {
            "compute", "publish_model", "model_artifact", "submit_provider_model",
            "provider_model_status", "provider_model_results",
        }:
            raise RuntimeError(f"This execution host does not provide `{event_kind}`.")
        else:
            result = None
        self.events.append(
            {
                **payload,
                "kind": event_kind,
                "timestamp": datetime.now(UTC).isoformat(),
                "payload": dict(payload),
            }
        )
        return result

    def log(self, message: str, level: str = "info", **metadata: object) -> object:
        """Append an inspectable job log entry."""
        if level not in {"debug", "info", "warning", "error", "critical"}:
            raise ValueError("Unsupported log level.")
        return self._emit("log", message=str(message), level=level, **metadata)

    def abort(self, reason: str = "Aborted by workspace code.") -> NoReturn:
        """Cancel this run and stop executing immediately.

        The host records the reason and cancels allocated compute. Other runs
        and future scheduled invocations are unaffected. Standalone contexts
        record an abort event and raise WorkAborted. This deliberately inherits
        BaseException so routine ``except Exception`` handlers do not swallow it.
        """
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 8000:
            raise ValueError("An abort reason must contain 1 to 8,000 characters.")
        self._emit("abort", reason=reason)
        raise WorkAborted(reason)

    def check_cancelled(self) -> None:
        """Ask the host to check cancellation and the run deadline.

        Call between batches in long loops. Standalone execution has no host
        deadline. Hosted workers also enforce cancellation independently.
        """
        callback = self.callbacks.get("check_cancelled")
        if callback is not None:
            callback()

    def notify(self, title: str, message: str = "", severity: str = "info") -> object:
        """Request a notification from the host."""
        if severity not in {"info", "success", "warning", "error", "critical"}:
            raise ValueError("Unsupported notification severity.")
        return self._emit("notify", title=title, message=message, severity=severity)

    def _operation(self, name: str, /, **arguments: object) -> Any:  # noqa: ANN401
        callback = self.callbacks.get(name)
        if callback is None:
            raise RuntimeError(f"This execution host does not provide `{name}`.")
        return callback(**arguments)

    def listen(
        self, channel: str, *, interval: float | None = None, duration: float | None = None
    ) -> Iterator[SignalSample]:
        """Yield live observations without recording, or sample latest values at an interval.

        The live subscription uses the host's bounded viewer stream. Slow consumers
        can miss updates. Use recorded history for complete retrospective processing.
        """
        if interval is not None and (not math.isfinite(interval) or not 0.1 <= interval <= 60):
            raise ValueError("Polling intervals must be between 0.1 and 60 seconds.")
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            raise ValueError("Provide a finite positive duration.")
        deadline = None if duration is None else time.monotonic() + duration
        if interval is None:
            subscription = self._operation("signal_stream", action="open", channel=channel)
            request = {"channel": subscription["channel"], "listener": subscription["listener"]}
            try:
                while deadline is None or time.monotonic() < deadline:
                    timeout = (
                        5.0
                        if deadline is None
                        else min(5.0, max(0.001, deadline - time.monotonic()))
                    )
                    sample = self._operation(
                        "signal_stream", action="next", timeout=timeout, **request
                    )
                    if sample:
                        yield SignalSample(sample["channel"], sample["timestamp"], sample["value"])
            except BaseException:
                # A cancelled or disconnected host may reject cleanup as well. Keep the
                # original failure; the host lease expires if the close cannot arrive.
                with suppress(Exception):
                    self._operation("signal_stream", action="close", **request)
                raise
            else:
                self._operation("signal_stream", action="close", **request)
            return
        previous = None
        while deadline is None or time.monotonic() < deadline:
            sample = self._operation("read_signal", channel=channel)
            if sample and sample["timestamp"] != previous:
                previous = sample["timestamp"]
                yield SignalSample(sample["channel"], previous, sample["value"])
            delay = (
                interval
                if deadline is None
                else min(interval, max(0.0, deadline - time.monotonic()))
            )
            time.sleep(delay)

    def set_acquisition(self, section: str, enabled: bool, *, channel: str | None = None) -> object:
        """Enable or pause a DAQ section or one of its channel bindings in this job."""
        return self._operation("set_acquisition", section=section, enabled=enabled, channel=channel)

    def publish_channel(
        self, key: str, value: float | list[float], *, timestamp: str | None = None, unit: str = ""
    ) -> str:
        """Publish a scalar or waveform to this job's named organization channel."""
        timestamp = timestamp if timestamp is not None else datetime.now(UTC).isoformat()
        return str(
            self._operation("publish_channel", key=key, value=value, timestamp=timestamp, unit=unit)
        )

    def send_email(self, message: EmailMessage, *, delivery_key: str) -> object:
        """Send one email per job and delivery key. Reuse the key for retries."""
        return self._operation(
            "send_email",
            recipient=message.recipient,
            subject=message.subject,
            body=message.body,
            delivery_key=delivery_key,
        )

    def create_object(self, kind: str, name: str, *, key: str, description: str = "") -> str:
        """Create a document page or folder once per job and key."""
        return str(
            self._operation("create_object", kind=kind, name=name, key=key, description=description)
        )

    def create_event(self, title: str, *, key: str, **evidence: object) -> str:
        """Create a job-produced event once for a logical key and return its reference."""
        return str(self._operation("create_event", title=title, key=key, **evidence))

    def update_event(
        self, reference: str, *, ended_at: str | None = None, message: str | None = None
    ) -> object:
        """Update the end time or description of an event produced by this job."""
        return self._operation(
            "update_event", reference=reference, ended_at=ended_at, message=message
        )

    def finding(self, title: str, score: float | None = None, **metadata: object) -> object:
        """Create a finding with a score, explanation and source evidence.

        The host persists and links the finding to this execution. Metadata can
        include ``message``, ``kind``, dataset/model references and observations.
        ``sources`` accepts a JSON list of website, text or object evidence;
        the host owns validation, access checks and provenance attribution.
        The existing ``detection`` callback keeps older hosts compatible.
        """
        if not isinstance(title, str) or not title.strip():
            raise ValueError("A finding requires a title.")
        if score is not None and (isinstance(score, bool) or not math.isfinite(float(score))):
            raise ValueError("Finding score must be finite.")
        return self._emit(
            "detection",
            title=title.strip(),
            score=None if score is None else float(score),
            **metadata,
        )

    def detection(self, title: str, score: float | None = None, **metadata: object) -> object:
        """Compatibility alias for :meth:`finding`."""
        return self.finding(title, score=score, **metadata)

    def metric(self, name: str, value: float, step: int | None = None) -> object:
        """Record a named finite KPI, optionally at a training step."""
        if not str(name).strip() or not math.isfinite(float(value)):
            raise ValueError("Metrics require a name and a finite value.")
        if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 0):
            raise ValueError("Metric step must be a nonnegative integer.")
        return self._emit("metric", name=name, value=float(value), step=step)

    def publish_model(
        self,
        path: str | Path,
        name: str,
        metrics: Mapping[str, float] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> object:
        """Publish a local ONNX file through the host's durable model storage.

        The host owns authorization, storage, versioning, and registry sync.
        This call returns only after the host has accepted the artifact.
        """
        artifact = Path(path).expanduser().resolve()
        if artifact.suffix.lower() != ".onnx" or not artifact.is_file():
            raise ValueError("Model publication requires an existing .onnx file.")
        if not name.strip():
            raise ValueError("A model name is required.")
        model_metrics = {key: float(value) for key, value in (metrics or {}).items()}
        if any(not math.isfinite(value) for value in model_metrics.values()):
            raise ValueError("Model metrics must be finite.")
        return self._emit(
            "publish_model",
            path=str(artifact),
            name=name,
            metrics=model_metrics,
            metadata=dict(metadata or {}),
        )

    def artifact(
        self,
        path: str | Path,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> object:
        """Save a regular output file of at most 64 MiB with a SHA-256 checksum.

        Hosted work must create the file inside its execution directory. The
        host persists it under the run's owner and returns its file reference.
        A standalone context keeps a copy under ``artifact_directory`` (default
        ``.anomx/artifacts`` in the directory where the context was created).
        Names are portable basenames; metadata must be finite JSON, at most
        64 KiB. Repeated hosted uploads of the same name and bytes are idempotent.
        """
        from anomx.execution.work.artifacts import (
            artifact_metadata,
            artifact_name,
            read_artifact,
            store_local_artifact,
        )

        source = Path(path).expanduser().resolve()
        output_name = artifact_name(source.name if name is None else name)
        output_metadata = artifact_metadata(metadata)
        content = read_artifact(source)
        descriptor = {
            "name": output_name,
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
            "metadata": output_metadata,
        }
        if "artifact" in self.callbacks:
            return self._emit("artifact", path=str(source), **descriptor)
        stored = store_local_artifact(
            self.artifact_directory, output_name, content, output_metadata
        )
        self._emit("artifact", **stored)
        return stored

    def compute(
        self,
        code: str,
        inputs: Mapping[str, Any] | None = None,
        target: str | None = None,
    ) -> object:
        """Submit a compute block to the work item's selected compute target."""
        if not str(code).strip():
            raise ValueError("Compute code cannot be empty.")
        compile(code, "<anomx-compute>", "exec")
        return self._emit(
            "compute",
            code=code,
            inputs=dict(self.inputs if inputs is None else inputs),
            target=target,
        )

    def run_graph(self, graph: Mapping[str, Any]) -> object:
        """Execute a portable graph with this context's host and data services."""
        from anomx.execution.work.graph import WorkGraph

        definition = WorkGraph.from_dict(graph)
        if "graph" in self.callbacks:
            return self.callbacks["graph"](graph=dict(graph), inputs=self.inputs)

        def execute(step: WorkStep, inputs: dict[str, Any]) -> object:
            if step.runtime != "task":
                return self.compute(
                    step.code,
                    inputs=inputs,
                    target=None if step.runtime == "default" else step.runtime,
                )
            context = WorkContext(
                self.callbacks,
                self.data_loader,
                inputs=inputs,
                job_id=self.job_id,
                run_id=self.run_id,
                artifact_directory=self.artifact_directory,
            )
            namespace = {
                "__name__": "__anomx_work__",
                "work": context,
                "inputs": inputs,
                "context": inputs,
                "result": None,
            }
            with context.activate():
                exec(compile(step.code, f"<work:{step.id}>", "exec"), namespace, namespace)
            return namespace["result"]

        return definition.execute(execute, inputs=self.inputs)

    def load_model(self, reference: str) -> ONNXModel:
        """Load a stored ONNX model through the host's scoped artifact access.

        Training code and storage credentials never enter the inference session.
        The host returns the self-contained graph and its SHA-256 checksum.
        """
        from anomx.models.onnx import ONNXModel

        response = self._emit("model_artifact", reference=str(reference))
        if not isinstance(response, dict) or not isinstance(response.get("artifact_base64"), str):
            raise ValueError("The host returned an invalid model artifact.")
        encoded = response["artifact_base64"]
        if len(encoded) > 64 * 1024 * 1024 * 4 // 3 + 4:
            raise ValueError("Model artifacts must be at most 64 MiB.")
        payload = base64.b64decode(encoded, validate=True)
        if len(payload) > 64 * 1024 * 1024:
            raise ValueError("Model artifacts must be at most 64 MiB.")
        if hashlib.sha256(payload).hexdigest() != response.get("checksum_sha256"):
            raise ValueError("The model artifact checksum does not match.")
        return ONNXModel(payload)

    def infer_model(
        self,
        reference: str,
        inputs: Mapping[str, Any] | None = None,
        *,
        files: Mapping[str, str | Path | Sequence[str | Path]] | None = None,
        timeout_seconds: float = 3600,
        poll_seconds: float = 5,
    ) -> dict[str, Any]:
        """Run an imported provider model and retain its outputs through the host.

        Inputs follow the model's discovered schema. File fields accept local paths
        via ``files``, or host file references via ``inputs``. Credentials stay in
        the host. Results contain artifact references and bounded output previews.
        Cancellation stops waiting; a remote provider may continue its own job.
        """
        from anomx.execution.work.provider_models import infer_model

        return infer_model(
            self, reference, inputs, files=files,
            timeout_seconds=timeout_seconds, poll_seconds=poll_seconds,
        )

    def dataset(
        self,
        channels: Sequence[str],
        *,
        start: str | None = None,
        end: str | None = None,
        frequency: str | None = None,
    ) -> Dataset:
        """Load channel references through the legacy Darts-compatible channel API."""
        from anomx.integrations.darts.datasets import Dataset

        if self.data_loader is None:
            raise RuntimeError("This execution host does not provide a dataset loader.")
        return Dataset.from_channels(
            channels,
            loader=self.data_loader,
            start=start,
            end=end,
            frequency=frequency,
        )


def get_work_context() -> WorkContext:
    """Return the context activated by the current execution host."""
    context = _active_context.get()
    if context is None:
        raise RuntimeError("No work context is active. Use `with work.activate():`. ")
    return context


__all__ = [
    "EmailMessage",
    "SignalSample",
    "WorkAborted",
    "WorkContext",
    "WorkGraph",
    "WorkStep",
    "get_work_context",
]
