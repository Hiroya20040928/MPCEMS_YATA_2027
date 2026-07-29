"""Replay a historical race through the production UDP telemetry receiver."""

from __future__ import annotations

import json
import math
import socket
import time
import uuid
from pathlib import Path

import pandas as pd
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .virtual_clock import format_utc


THROTTLE_KEYS = ("throttle_pct", "throttle_cmd_pct", "throttle_opening_pct")
MEASURED_SOC_KEYS = ("soc_meas", "battery_soc_meas")
RETROSPECTIVE_SOC_KEYS = ("soc_pred",)


def _finite(row: dict, *keys: str) -> float | None:
    for key in keys:
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return None


def load_replay_rows(path: str) -> list[dict]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"historical replay CSV was not found: {source}")
    frame = pd.read_csv(source, low_memory=False)
    time_col = "time_utc" if "time_utc" in frame.columns else "time"
    if time_col not in frame.columns:
        raise ValueError("historical replay CSV requires time_utc or time")
    required = {"s_km", "speed_kmh", "lat", "lon"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"historical replay CSV is missing columns: {', '.join(missing)}")
    timestamps = pd.to_datetime(frame[time_col], format="mixed", utc=True, errors="coerce")
    frame = frame.assign(_time_utc=timestamps).dropna(subset=["_time_utc"])
    frame = frame.sort_values("_time_utc").drop_duplicates("_time_utc", keep="last")
    if frame.empty:
        raise ValueError("historical replay CSV contains no valid UTC rows")
    return frame.to_dict(orient="records")


class HistoricalTelemetryReplayNode(Node):
    def __init__(self) -> None:
        super().__init__("historical_telemetry_replay_node")
        self.declare_parameter("csv_path", "")
        self.declare_parameter("target_host", "127.0.0.1")
        self.declare_parameter("target_port", 52001)
        self.declare_parameter("replay_rate", 1.0)
        self.declare_parameter("start_row", 0)
        self.declare_parameter("stop_after_rows", 0)
        self.declare_parameter("auto_start", False)
        self.declare_parameter("timer_period_sec", 0.05)
        self.declare_parameter("max_packets_per_tick", 200)
        self.declare_parameter("replay_source", "historical_measured_trajectory")

        self.rows = load_replay_rows(str(self.get_parameter("csv_path").value))
        self.target = (
            str(self.get_parameter("target_host").value),
            int(self.get_parameter("target_port").value),
        )
        self.rate = max(0.01, float(self.get_parameter("replay_rate").value))
        self.start_row = max(0, min(len(self.rows) - 1, int(self.get_parameter("start_row").value)))
        requested_count = max(0, int(self.get_parameter("stop_after_rows").value))
        self.end_row = min(len(self.rows), self.start_row + requested_count) if requested_count else len(self.rows)
        self.max_packets_per_tick = max(1, int(self.get_parameter("max_packets_per_tick").value))
        self.replay_source = str(self.get_parameter("replay_source").value)
        self.throttle_available = any(
            _finite(row, *THROTTLE_KEYS) is not None for row in self.rows
        )
        measured_soc_available = any(
            _finite(row, *MEASURED_SOC_KEYS) is not None for row in self.rows
        )
        retrospective_soc_available = any(
            _finite(row, *RETROSPECTIVE_SOC_KEYS) is not None for row in self.rows
        )
        self.soc_source = (
            "measured"
            if measured_soc_available
            else ("retrospective_model_prediction" if retrospective_soc_available else "unavailable")
        )
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.session_id = str(uuid.uuid4())
        self.sequence = 0
        self.index = self.start_row
        self.running = False
        self.completed = False
        self.anchor_virtual = self._row_time(self.index)
        self.anchor_monotonic = time.monotonic()
        self.current_virtual = self.anchor_virtual

        self.pub_time = self.create_publisher(String, "/replay/time_utc", 10)
        self.pub_status = self.create_publisher(String, "/replay/status", 10)
        self.create_service(Trigger, "/replay/start", self._start)
        self.create_service(Trigger, "/replay/pause", self._pause)
        self.create_service(Trigger, "/replay/reset", self._reset)
        self.create_timer(max(0.01, float(self.get_parameter("timer_period_sec").value)), self._tick)
        if bool(self.get_parameter("auto_start").value):
            self._begin()
        self.get_logger().info(
            f"Historical replay loaded rows={len(self.rows)} range=[{self.start_row}, {self.end_row}); "
            "manual start is required unless auto_start=true"
        )

    @staticmethod
    def _iso(value) -> str:
        timestamp = pd.Timestamp(value).tz_convert("UTC")
        return format_utc(timestamp.to_pydatetime(warn=False))

    def _row_time(self, index: int) -> pd.Timestamp:
        return pd.Timestamp(self.rows[index]["_time_utc"]).tz_convert("UTC")

    def _virtual_now(self) -> pd.Timestamp:
        if not self.running:
            return self.current_virtual
        elapsed = max(0.0, time.monotonic() - self.anchor_monotonic) * self.rate
        return self.anchor_virtual + pd.Timedelta(seconds=elapsed)

    def _begin(self) -> None:
        if self.completed or self.index >= self.end_row:
            return
        self.anchor_virtual = self.current_virtual
        self.anchor_monotonic = time.monotonic()
        self.running = True

    def _start(self, _request, response):
        if self.completed:
            response.success = False
            response.message = "replay is complete; call /replay/reset first"
            return response
        self._begin()
        response.success = True
        response.message = "historical telemetry replay started"
        return response

    def _pause(self, _request, response):
        self.current_virtual = self._virtual_now()
        self.running = False
        response.success = True
        response.message = "historical telemetry replay paused; UDP telemetry will become stale"
        return response

    def _reset(self, _request, response):
        self.running = False
        self.completed = False
        self.index = self.start_row
        self.current_virtual = self._row_time(self.index)
        self.anchor_virtual = self.current_virtual
        self.anchor_monotonic = time.monotonic()
        self.sequence = 0
        self.session_id = str(uuid.uuid4())
        response.success = True
        response.message = "historical telemetry replay reset and paused"
        return response

    def _payload(self, row: dict) -> dict:
        now_unix = time.time()
        payload = {
            "type": "solar_state",
            "protocol_version": 2,
            "session_id": self.session_id,
            "sequence": self.sequence,
            "ts_unix": now_unix,
            "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat().replace("+00:00", "Z"),
            "historical_time_utc": self._iso(row["_time_utc"]),
            "replay_source": self.replay_source,
            "throttle_available": self.throttle_available,
            "soc_source": self.soc_source,
        }
        aliases = {
            "speed_kmh": ("speed_kmh",),
            "s_km": ("s_km",),
            "lat": ("lat",),
            "lon": ("lon",),
            "alt_m": ("alt_m", "altitude_m"),
            "soc": (*MEASURED_SOC_KEYS, *RETROSPECTIVE_SOC_KEYS),
            "throttle_pct": THROTTLE_KEYS,
            "batt_current_a": ("battery_current_a_obs", "battery_current_a"),
            "batt_voltage_v": ("battery_voltage_v_obs", "battery_voltage_v"),
            "solar_power_w": ("solar_power_w_obs",),
            "headwind_ms": ("headwind_ms", "headwind_archive_ms"),
            "wind_speed_ms": ("wind_speed_ms",),
            "wind_dir_deg": ("wind_dir_deg",),
            "course_deg": ("course_deg", "heading_deg"),
            "GHI": ("GHI_archive", "GHI_effective"),
            "Tamb_C": ("Tamb_C", "Tamb_archive_C"),
            "slope_pct": ("slope_pct",),
        }
        for target, keys in aliases.items():
            value = _finite(row, *keys)
            if value is not None:
                payload[target] = value
        return payload

    def _publish_status(self) -> None:
        status = {
            "state": "complete" if self.completed else ("running" if self.running else "paused"),
            "row_index": int(self.index),
            "start_row": int(self.start_row),
            "end_row": int(self.end_row),
            "total_rows": int(len(self.rows)),
            "replay_rate": float(self.rate),
            "historical_time_utc": self._iso(self.current_virtual),
            "throttle_available": self.throttle_available,
            "soc_source": self.soc_source,
        }
        self.pub_status.publish(String(data=json.dumps(status, ensure_ascii=False)))

    def _tick(self) -> None:
        target_time = self._virtual_now()
        if self.running:
            sent = 0
            while self.index < self.end_row and self._row_time(self.index) <= target_time:
                self.sequence += 1
                payload = self._payload(self.rows[self.index])
                self.sock.sendto(json.dumps(payload, ensure_ascii=False).encode("utf-8"), self.target)
                self.current_virtual = self._row_time(self.index)
                self.index += 1
                sent += 1
                if sent >= self.max_packets_per_tick:
                    break
            if self.index >= self.end_row:
                self.running = False
                self.completed = True
            elif sent < self.max_packets_per_tick:
                self.current_virtual = target_time
        self.pub_time.publish(String(data=self._iso(self.current_virtual)))
        self._publish_status()


def main() -> None:
    rclpy.init()
    node = HistoricalTelemetryReplayNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
