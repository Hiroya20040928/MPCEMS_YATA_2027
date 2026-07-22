"""Wall-clock/recorded-clock selection shared by live and SILS nodes."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone


def parse_utc(value: str) -> datetime:
    raw = str(value or "").strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        raise ValueError("virtual UTC timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def format_utc(value: datetime) -> str:
    """Return one unambiguous ROS-friendly UTC timestamp."""
    if value.tzinfo is None:
        raise ValueError("UTC timestamps must include a timezone")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


class VirtualUtcClock:
    """Use recorded UTC when supplied, otherwise retain normal wall-clock operation."""

    def __init__(self, *, max_extrapolation_sec: float = 0.5) -> None:
        self.max_extrapolation_sec = max(0.0, float(max_extrapolation_sec))
        self._utc: datetime | None = None
        self._received_monotonic: float | None = None

    @property
    def active(self) -> bool:
        return self._utc is not None

    def update(self, value: str, *, received_monotonic: float | None = None) -> bool:
        try:
            parsed = parse_utc(value)
        except (TypeError, ValueError):
            return False
        self._utc = parsed
        self._received_monotonic = (
            time.monotonic() if received_monotonic is None else float(received_monotonic)
        )
        return True

    def now(self) -> datetime:
        if self._utc is None or self._received_monotonic is None:
            return datetime.now(timezone.utc)
        elapsed = max(0.0, time.monotonic() - self._received_monotonic)
        elapsed = min(elapsed, self.max_extrapolation_sec)
        return self._utc + timedelta(seconds=elapsed)
