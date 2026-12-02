"""Portable host callbacks for asynchronous model-provider inference."""
from __future__ import annotations

import base64
import math
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from anomx.execution.work import WorkContext


def infer_model(
    work: WorkContext,
    reference: str,
    inputs: Mapping[str, Any] | None,
    *,
    files: Mapping[str, str | Path | Sequence[str | Path]] | None,
    timeout_seconds: float,
    poll_seconds: float,
) -> dict[str, Any]:
    """Keep polling in the caller so individual host RPC calls stay bounded."""
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("A provider model reference is required.")
    if not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 86400:
        raise ValueError("Choose a timeout between 1 and 86400 seconds.")
    if not math.isfinite(poll_seconds) or not 1 <= poll_seconds <= 60:
        raise ValueError("Choose a polling interval between 1 and 60 seconds.")
    values = dict(inputs or {})
    total = 0
    for name, paths in (files or {}).items():
        if name in values:
            raise ValueError(f"Provide {name} through inputs or files, not both.")
        uploaded = []
        for path in [paths] if isinstance(paths, (str, Path)) else paths:
            source = Path(path).expanduser().resolve()
            if not source.is_file() or source.stat().st_size > 16 * 1024 * 1024 - total:
                raise ValueError("Model inputs must be regular files totalling at most 16 MiB.")
            with source.open("rb") as handle:
                content = handle.read(16 * 1024 * 1024 - total + 1)
            total += len(content)
            if total > 16 * 1024 * 1024:
                raise ValueError("Model inputs must total at most 16 MiB.")
            uploaded.append({
                "filename": source.name, "content_base64": base64.b64encode(content).decode(),
            })
        values[name] = uploaded
    work.check_cancelled()
    submitted = work._emit(
        "submit_provider_model", reference=reference, inputs=values, request_id=str(uuid.uuid4()),
    )
    if not isinstance(submitted, dict) or not isinstance(submitted.get("receipt"), str):
        raise ValueError("The host returned an invalid provider submission receipt.")
    receipt = submitted["receipt"]
    deadline = time.monotonic() + timeout_seconds
    while True:
        work.check_cancelled()
        status = work._emit("provider_model_status", receipt=receipt)
        if not isinstance(status, dict) or not isinstance(status.get("state"), str):
            raise ValueError("The host returned an invalid provider job status.")
        if status.get("failed"):
            raise RuntimeError(
                f"Provider inference {submitted.get('job_id', receipt)} "
                f"ended with {status['state']}.",
            )
        if status.get("completed"):
            result = work._emit("provider_model_results", receipt=receipt)
            if not isinstance(result, dict):
                raise ValueError("The host returned invalid provider results.")
            return result
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Provider inference is still pending (job {submitted.get('job_id', receipt)}). "
                "Check the provider before resubmitting.",
            )
        time.sleep(min(poll_seconds, remaining))
