from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FreshnessResult:
    state: str
    health: float
    diagnostic: str


def evaluate_freshness(
    *,
    elapsed_sec: float,
    ages_sec: dict[str, float | None],
    required: tuple[str, ...],
    timeout_sec: float,
    startup_grace_sec: float,
) -> FreshnessResult:
    if elapsed_sec < startup_grace_sec:
        return FreshnessResult("STARTING", 0.25, "waiting for required solar telemetry")

    missing = [name for name in required if ages_sec.get(name) is None]
    stale = [
        name
        for name in required
        if ages_sec.get(name) is not None and float(ages_sec[name]) > timeout_sec
    ]
    if missing:
        return FreshnessResult("DEGRADED", 0.2, "missing: " + ", ".join(missing))
    if stale:
        return FreshnessResult("DEGRADED", 0.4, "stale: " + ", ".join(stale))
    return FreshnessResult("RUNNING", 1.0, "solar telemetry and planner inputs are fresh")
