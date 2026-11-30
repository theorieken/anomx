"""Publish time series from a standalone Python integration."""

from __future__ import annotations

from datetime import UTC, datetime

from anomx.integrations.platform.client import PlatformClient, PlatformError


def publish_channel(
    key: str,
    value: float | list[float],
    *,
    timestamp: str | None = None,
    unit: str = "",
    client: PlatformClient | None = None,
) -> str:
    """Publish a scalar or waveform under the authenticated account and return its channel.

    The account needs DAQ Management permission. Supply the same timestamp to retry
    the same historical sample. The first sample establishes shape and unit.
    """
    client = client or PlatformClient.from_env()
    prefix = "/data" if client.url.rstrip("/").endswith("/v1") else ""
    response = client.post(
        f"{prefix}/channels/publish",
        {
            "key": key,
            "value": value,
            "unit": unit,
            "timestamp": timestamp if timestamp is not None else datetime.now(UTC).isoformat(),
        },
    )
    if not isinstance(response, dict) or not isinstance(response.get("channel"), str):
        raise PlatformError("The platform did not return a published channel reference.")
    return str(response["channel"])
