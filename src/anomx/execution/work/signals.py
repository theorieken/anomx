"""Portable signal observations and job-authored email messages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SignalSample:
    """One channel observation with its source timestamp."""

    channel: str
    timestamp: str
    value: object


@dataclass(frozen=True, slots=True)
class EmailMessage:
    """Plain-text email sent by a host on behalf of the job owner."""

    recipient: str
    subject: str
    body: str
