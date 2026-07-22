from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CommandDecision:
    target_kmh: float
    mode: str
    valid: bool
    reason: str


def decide_command(
    *,
    now_sec: float,
    start_sec: float,
    startup_hold_sec: float,
    permit: bool,
    permit_age_sec: float | None,
    permit_timeout_sec: float,
    input_age_sec: float | None,
    input_timeout_sec: float,
    requested_kmh: float,
    requested_mode: str,
    safe_speed_kmh: float = 0.0,
) -> CommandDecision:
    if not permit or permit_age_sec is None or permit_age_sec > permit_timeout_sec:
        return CommandDecision(float(safe_speed_kmh), "stop", False, "supervisor permit missing or stale")
    if now_sec - start_sec < startup_hold_sec:
        return CommandDecision(float(safe_speed_kmh), "stop", False, "startup hold")
    if input_age_sec is None or input_age_sec > input_timeout_sec:
        return CommandDecision(float(safe_speed_kmh), "stop", False, "planner command missing or stale")
    if not math.isfinite(float(requested_kmh)):
        return CommandDecision(float(safe_speed_kmh), "stop", False, "planner command is non-finite")
    return CommandDecision(max(0.0, float(requested_kmh)), str(requested_mode or "stop"), True, "valid")
