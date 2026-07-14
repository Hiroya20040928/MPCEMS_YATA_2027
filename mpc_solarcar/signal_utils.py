from __future__ import annotations

import math
import time


def finite_float(value, default: float = math.nan) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    return out if math.isfinite(out) else float(default)


def fresh_enough(last_time_sec: float | None, now_sec: float | None, timeout_sec: float) -> bool:
    if last_time_sec is None or now_sec is None:
        return False
    if timeout_sec <= 0.0:
        return True
    return (float(now_sec) - float(last_time_sec)) <= float(timeout_sec)


def slew_limit(
    previous: float,
    target: float,
    dt_sec: float,
    rise_rate: float | None = None,
    fall_rate: float | None = None,
) -> float:
    prev = finite_float(previous, 0.0)
    tgt = finite_float(target, prev)
    dt = max(0.0, finite_float(dt_sec, 0.0))
    delta = tgt - prev
    if delta >= 0.0 and rise_rate is not None and rise_rate > 0.0:
        delta = min(delta, float(rise_rate) * dt)
    if delta < 0.0 and fall_rate is not None and fall_rate > 0.0:
        delta = max(delta, -float(fall_rate) * dt)
    return prev + delta


class RobustScalarFilter:
    def __init__(
        self,
        *,
        tau_sec: float = 0.5,
        initial_value: float = math.nan,
        min_value: float | None = None,
        max_value: float | None = None,
        rise_rate: float | None = None,
        fall_rate: float | None = None,
    ) -> None:
        self.tau_sec = max(0.0, finite_float(tau_sec, 0.5))
        self.value = finite_float(initial_value, math.nan)
        self.min_value = min_value
        self.max_value = max_value
        self.rise_rate = rise_rate
        self.fall_rate = fall_rate
        self.last_time = None

    def reset(self, value: float, *, now: float | None = None) -> float:
        self.value = finite_float(value, self.value)
        self.last_time = time.monotonic() if now is None else float(now)
        return self.value

    def update(self, value: float, *, now: float | None = None) -> float:
        raw = finite_float(value, math.nan)
        timestamp = time.monotonic() if now is None else float(now)
        if not math.isfinite(raw):
            self.last_time = timestamp
            return self.value
        if not math.isfinite(self.value):
            self.value = raw
            self.last_time = timestamp
            return self._clamp(self.value)
        dt = 0.0 if self.last_time is None else max(0.0, timestamp - self.last_time)
        if self.tau_sec > 0.0 and dt > 0.0:
            alpha = 1.0 - math.exp(-dt / self.tau_sec)
            candidate = self.value + alpha * (raw - self.value)
        else:
            candidate = raw
        candidate = slew_limit(self.value, candidate, dt, self.rise_rate, self.fall_rate)
        self.value = self._clamp(candidate)
        self.last_time = timestamp
        return self.value

    def _clamp(self, value: float) -> float:
        out = finite_float(value, self.value)
        if self.min_value is not None:
            out = max(float(self.min_value), out)
        if self.max_value is not None:
            out = min(float(self.max_value), out)
        return out


class SmoothRateLimiter:
    def __init__(
        self,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
        tau_sec: float = 0.0,
        rise_rate: float | None = None,
        fall_rate: float | None = None,
        deadband: float = 0.0,
        quantize_step: float = 0.0,
        initial_value: float = 0.0,
    ) -> None:
        self.min_value = min_value
        self.max_value = max_value
        self.tau_sec = max(0.0, finite_float(tau_sec, 0.0))
        self.rise_rate = rise_rate
        self.fall_rate = fall_rate
        self.deadband = max(0.0, finite_float(deadband, 0.0))
        self.quantize_step = max(0.0, finite_float(quantize_step, 0.0))
        self.value = self._clamp(finite_float(initial_value, 0.0))
        self.last_time = None

    def reset(self, value: float, *, now: float | None = None) -> float:
        self.value = self._clamp(finite_float(value, self.value))
        self.last_time = time.monotonic() if now is None else float(now)
        return self.value

    def update(self, target: float, *, now: float | None = None) -> float:
        timestamp = time.monotonic() if now is None else float(now)
        raw_target = self._clamp(finite_float(target, self.value))
        if self.last_time is None:
            self.last_time = timestamp
            self.value = raw_target
            return self._postprocess(self.value, reference=self.value)
        dt = max(0.0, timestamp - self.last_time)
        if self.tau_sec > 0.0 and dt > 0.0:
            alpha = 1.0 - math.exp(-dt / self.tau_sec)
            shaped = self.value + alpha * (raw_target - self.value)
        else:
            shaped = raw_target
        limited = slew_limit(self.value, shaped, dt, self.rise_rate, self.fall_rate)
        self.value = self._postprocess(self._clamp(limited), reference=self.value)
        self.last_time = timestamp
        return self.value

    def _clamp(self, value: float) -> float:
        out = finite_float(value, 0.0)
        if self.min_value is not None:
            out = max(float(self.min_value), out)
        if self.max_value is not None:
            out = min(float(self.max_value), out)
        return out

    def _postprocess(self, value: float, *, reference: float) -> float:
        out = float(value)
        if abs(out - reference) < self.deadband:
            out = float(reference)
        if self.quantize_step > 0.0:
            out = round(out / self.quantize_step) * self.quantize_step
        return self._clamp(out)
