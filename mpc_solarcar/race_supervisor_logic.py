from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SupervisorResult:
    state: str
    command_permit: bool
    progress_enabled: bool
    reason: str


class RaceSupervisor:
    """Fail-closed race lifecycle independent of ROS transport."""

    def __init__(
        self,
        *,
        start_speed_kmh: float = 3.0,
        start_hold_sec: float = 3.0,
        start_radius_m: float = 150.0,
    ) -> None:
        self.start_speed_kmh = max(0.1, float(start_speed_kmh))
        self.start_hold_sec = max(0.0, float(start_hold_sec))
        self.start_radius_m = max(1.0, float(start_radius_m))
        self.armed = False
        self.racing = False
        self._motion_since: float | None = None

    def arm(self) -> None:
        self.armed = True

    def disarm(self) -> None:
        self.armed = False
        self.racing = False
        self._motion_since = None

    def update(
        self,
        *,
        now_sec: float,
        preflight_running: bool,
        speed_kmh: float | None,
        start_distance_m: float | None,
        schedule_allows_drive: bool = True,
        telemetry_fresh: bool = True,
        finished: bool = False,
    ) -> SupervisorResult:
        if finished:
            self.racing = False
            return SupervisorResult("FINISHED", False, False, "race distance reached")
        if not self.armed:
            self._motion_since = None
            return SupervisorResult("PREFLIGHT", False, False, "operator arm is required")
        if not preflight_running:
            self._motion_since = None
            return SupervisorResult("DEGRADED", False, False, "preflight is not RUNNING")
        if not telemetry_fresh:
            return SupervisorResult("DEGRADED", False, self.racing, "required telemetry is stale")
        if not schedule_allows_drive:
            self._motion_since = None
            return SupervisorResult("SCHEDULED_STOP", False, False, "outside drive window")
        if self.racing:
            return SupervisorResult("RACING", True, True, "race start latched")

        near_start = (
            start_distance_m is not None
            and math.isfinite(float(start_distance_m))
            and 0.0 <= float(start_distance_m) <= self.start_radius_m
        )
        moving = speed_kmh is not None and math.isfinite(float(speed_kmh)) and float(speed_kmh) >= self.start_speed_kmh
        if near_start and moving:
            if self._motion_since is None:
                self._motion_since = float(now_sec)
            if float(now_sec) - self._motion_since >= self.start_hold_sec:
                self.racing = True
                return SupervisorResult("RACING", True, True, "GPS and sustained speed start quorum passed")
            return SupervisorResult("ARMED", False, False, "confirming sustained start motion")
        self._motion_since = None
        reason = "waiting for GPS near route start" if not near_start else "waiting for sustained vehicle motion"
        return SupervisorResult("ARMED", False, False, reason)
