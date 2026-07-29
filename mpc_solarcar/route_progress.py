from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat0: float, lon0: float, lat1: float, lon1: float) -> float:
    p0 = math.radians(float(lat0))
    p1 = math.radians(float(lat1))
    dp = p1 - p0
    dl = math.radians(float(lon1) - float(lon0))
    a = math.sin(dp / 2.0) ** 2 + math.cos(p0) * math.cos(p1) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def project_to_route(lat: float, lon: float, route: np.ndarray) -> tuple[float, float]:
    """Return nearest route progress [km] and cross-track distance [m]."""
    if route.ndim != 2 or route.shape[0] < 2 or route.shape[1] < 3:
        return math.nan, math.inf
    lat_ref = math.radians(float(lat))
    scale_x = EARTH_RADIUS_M * math.cos(lat_ref) * math.pi / 180.0
    scale_y = EARTH_RADIUS_M * math.pi / 180.0
    px = (route[:, 1] - float(lon)) * scale_x
    py = (route[:, 0] - float(lat)) * scale_y
    best = (math.nan, math.inf)
    for idx in range(len(route) - 1):
        ax, ay = float(px[idx]), float(py[idx])
        bx, by = float(px[idx + 1]), float(py[idx + 1])
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        alpha = 0.0 if denom <= 1.0e-12 else max(0.0, min(1.0, -(ax * dx + ay * dy) / denom))
        cross = math.hypot(ax + alpha * dx, ay + alpha * dy)
        if cross < best[1]:
            progress = float(route[idx, 2]) + alpha * (float(route[idx + 1, 2]) - float(route[idx, 2]))
            best = (progress, cross)
    return best


@dataclass
class ProgressFusion:
    progress_km: float = 0.0
    gps_gain: float = 0.25
    max_cross_track_m: float = 500.0
    max_backtrack_km: float = 0.02
    max_jump_km: float = 0.5

    def wheel_step(self, speed_kmh: float, dt_sec: float, *, enabled: bool) -> float:
        if enabled and math.isfinite(float(speed_kmh)) and 0.0 < float(dt_sec) <= 3.0:
            self.progress_km += max(0.0, float(speed_kmh)) * float(dt_sec) / 3600.0
        return self.progress_km

    def gps_update(self, gps_progress_km: float, cross_track_m: float, *, enabled: bool) -> float:
        if not enabled or not math.isfinite(float(gps_progress_km)) or float(cross_track_m) > self.max_cross_track_m:
            return self.progress_km
        delta = float(gps_progress_km) - self.progress_km
        if delta < -self.max_backtrack_km or abs(delta) > self.max_jump_km:
            return self.progress_km
        self.progress_km += max(-self.max_backtrack_km, self.gps_gain * delta)
        return self.progress_km
