from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import pandas as pd
import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32, String

from .virtual_clock import VirtualUtcClock


def _timestamp_ns(value) -> int:
    return int(pd.Timestamp(value).value)


class WindCorrectionNode(Node):
    def __init__(self) -> None:
        super().__init__("wind_correction_node")
        self.declare_parameter("forecast_csv", "")
        self.declare_parameter("corrected_forecast_csv", "outputs/runtime/live_forecast_corrected.csv")
        self.declare_parameter("forecast_time_tz", "Australia/Darwin")
        self.declare_parameter("publish_period_sec", 30.0)
        self.declare_parameter("measurement_sigma_ms", 1.0)
        self.declare_parameter("correlation_distance_km", 300.0)
        self.declare_parameter("fallback_correlation_time_h", 3.0)
        self.declare_parameter("forecast_sigma0_ms", 1.5)
        self.declare_parameter("forecast_variance_growth_per_hour", 0.05)
        self.declare_parameter("planning_quantile", 0.5)
        self.declare_parameter("confidence_z", 1.96)
        self.declare_parameter("min_sigma_ms", 0.2)
        self.declare_parameter("preferred_source", "auto")
        self.declare_parameter("use_exp_distance_decay", True)
        self.declare_parameter("virtual_time_topic", "")

        self.forecast_csv = Path(str(self.get_parameter("forecast_csv").value or "")).expanduser()
        self.corrected_csv = Path(str(self.get_parameter("corrected_forecast_csv").value or "")).expanduser()
        self.forecast_time_tz = str(self.get_parameter("forecast_time_tz").value or "Australia/Darwin")
        self.measurement_sigma = max(0.0, float(self.get_parameter("measurement_sigma_ms").value))
        self.correlation_distance_km = max(1.0, float(self.get_parameter("correlation_distance_km").value))
        self.correlation_time_h = max(0.25, float(self.get_parameter("fallback_correlation_time_h").value))
        self.forecast_sigma0 = max(0.0, float(self.get_parameter("forecast_sigma0_ms").value))
        self.variance_growth = max(0.0, float(self.get_parameter("forecast_variance_growth_per_hour").value))
        self.planning_quantile = min(0.999, max(0.001, float(self.get_parameter("planning_quantile").value)))
        self.confidence_z = max(0.1, float(self.get_parameter("confidence_z").value))
        self.min_sigma = max(0.0, float(self.get_parameter("min_sigma_ms").value))
        self.use_exp_distance_decay = bool(self.get_parameter("use_exp_distance_decay").value)
        self.quantile_z = float(NormalDist().inv_cdf(self.planning_quantile))
        self.virtual_clock = VirtualUtcClock()

        self.latest_headwind = math.nan
        self.latest_s_km = math.nan
        self.latest_bias = 0.0
        self.base_df = None
        self.base_mtime = None
        self.pub_headwind = self.create_publisher(Float32, "/weather/headwind_corrected_ms", 10)
        self.pub_status = self.create_publisher(String, "/weather/wind_correction_status", 10)
        self.create_subscription(Float32, "/weather/headwind_meas_ms", self._on_headwind, 10)
        self.create_subscription(Float32, "/vehicle/s_km", self._on_s, 10)
        virtual_time_topic = str(self.get_parameter("virtual_time_topic").value or "").strip()
        if virtual_time_topic:
            self.create_subscription(
                String,
                virtual_time_topic,
                lambda msg: self.virtual_clock.update(msg.data),
                10,
            )
        self.timer = self.create_timer(max(1.0, float(self.get_parameter("publish_period_sec").value)), self._step)
        self.get_logger().info(f"WindCorrectionNode started: {self.forecast_csv} -> {self.corrected_csv}")

    def _on_headwind(self, msg: Float32) -> None:
        self.latest_headwind = float(msg.data)

    def _on_s(self, msg: Float32) -> None:
        self.latest_s_km = float(msg.data)

    def _load_base(self) -> None:
        try:
            mtime = os.path.getmtime(self.forecast_csv)
        except Exception:
            return
        if self.base_mtime is not None and mtime <= self.base_mtime and self.base_df is not None:
            return
        df = pd.read_csv(self.forecast_csv)
        if "time" in df.columns:
            t = pd.to_datetime(df["time"], format="mixed", errors="coerce")
            if getattr(t.dt, "tz", None) is None:
                try:
                    t = t.dt.tz_localize(self.forecast_time_tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
                except Exception:
                    t = t.dt.tz_localize("UTC")
            else:
                t = t.dt.tz_convert("UTC")
            df["time"] = t
        self.base_df = df
        self.base_mtime = mtime

    def _interp_headwind_now(self, now_utc: datetime) -> float:
        if self.base_df is None or self.base_df.empty:
            return 0.0
        work = self.base_df
        if "time" in work.columns and work["time"].notna().any():
            idx = int(max(0, min(len(work) - 1, work["time"].searchsorted(pd.Timestamp(now_utc), side="right") - 1)))
            row = work.iloc[idx]
        else:
            row = work.iloc[0]
        try:
            return float(row.get("headwind_ms", 0.0))
        except Exception:
            return 0.0

    def _step(self) -> None:
        self._load_base()
        if self.base_df is None or self.base_df.empty:
            return
        now_utc = self.virtual_clock.now()
        base_now = self._interp_headwind_now(now_utc)
        if math.isfinite(self.latest_headwind):
            innovation = float(self.latest_headwind - base_now)
            self.latest_bias = 0.7 * float(self.latest_bias) + 0.3 * innovation
        corrected_now = base_now + self.latest_bias
        self.pub_headwind.publish(Float32(data=float(corrected_now)))

        df = self.base_df.copy()
        if "time" not in df.columns:
            df["time"] = [now_utc + pd.Timedelta(minutes=10 * i) for i in range(len(df))]
        if "s_km" not in df.columns:
            df["s_km"] = float(self.latest_s_km) if math.isfinite(self.latest_s_km) else 0.0
        current_s = float(self.latest_s_km) if math.isfinite(self.latest_s_km) else float(df["s_km"].iloc[0])

        corrected_values = []
        sigma_values = []
        for row in df.itertuples(index=False):
            t_utc = getattr(row, "time")
            dt_h = max(0.0, (pd.Timestamp(t_utc).to_pydatetime().astimezone(timezone.utc) - now_utc).total_seconds() / 3600.0)
            ds = abs(float(getattr(row, "s_km", current_s)) - current_s)
            time_decay = math.exp(-dt_h / self.correlation_time_h)
            dist_decay = math.exp(-ds / self.correlation_distance_km) if self.use_exp_distance_decay else 1.0 / (1.0 + ds / self.correlation_distance_km)
            decay = time_decay * dist_decay
            base = float(getattr(row, "headwind_ms", 0.0))
            mean = base + self.latest_bias * decay
            sigma = max(self.min_sigma, math.sqrt(self.forecast_sigma0 ** 2 + self.variance_growth * dt_h) + self.measurement_sigma * (1.0 - decay))
            corrected = mean + self.quantile_z * sigma
            corrected_values.append(corrected)
            sigma_values.append(sigma)

        df["headwind_base_ms"] = pd.to_numeric(df.get("headwind_ms", 0.0), errors="coerce").fillna(0.0)
        df["headwind_mean_ms"] = corrected_values
        df["headwind_sigma_ms"] = sigma_values
        df["headwind_lower_ms"] = df["headwind_mean_ms"] - self.confidence_z * df["headwind_sigma_ms"]
        df["headwind_upper_ms"] = df["headwind_mean_ms"] + self.confidence_z * df["headwind_sigma_ms"]
        df["headwind_ms"] = corrected_values
        out = df.copy()
        if pd.api.types.is_datetime64_any_dtype(out["time"]):
            out["time"] = out["time"].dt.tz_convert(self.forecast_time_tz).dt.strftime("%Y-%m-%d %H:%M:%S")
        self.corrected_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(self.corrected_csv, index=False)
        self.pub_status.publish(String(data=f"bias={self.latest_bias:.2f} corrected_now={corrected_now:.2f} out={self.corrected_csv}"))


def main() -> None:
    rclpy.init()
    node = WindCorrectionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
