from __future__ import annotations

import json
import math
import socket
import time
import uuid
from statistics import NormalDist

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Bool, Float32, Float64, String

from .signal_utils import RobustScalarFilter
from .telemetry_protocol import utc_iso_now, validate_source_timestamp


def _safe_float(payload: dict, *keys: str) -> float | None:
    for key in keys:
        if key not in payload:
            continue
        try:
            value = float(payload[key])
        except Exception:
            continue
        if math.isfinite(value):
            return value
    return None


def _parse_key_value_text(text: str) -> dict:
    payload: dict[str, object] = {}
    for token in text.replace(";", ",").replace("\n", ",").split(","):
        token = token.strip()
        if not token:
            continue
        sep = "=" if "=" in token else (":" if ":" in token else "")
        if not sep:
            continue
        key, value = token.split(sep, 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        try:
            payload[key] = float(value)
        except Exception:
            payload[key] = value
    return payload


def parse_text_payload(text: str) -> dict:
    raw = str(text or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return _parse_key_value_text(raw)


def headwind_component_ms(payload: dict) -> float | None:
    direct = _safe_float(payload, "headwind_ms")
    if direct is not None:
        return direct
    wind_speed = _safe_float(payload, "wind_speed_ms", "wind_ms")
    wind_dir = _safe_float(payload, "wind_dir_deg")
    course_deg = _safe_float(payload, "course_deg", "heading_deg")
    if wind_speed is None or wind_dir is None or course_deg is None:
        return None
    rel = math.radians((wind_dir - course_deg) % 360.0)
    return float(wind_speed * math.cos(rel))


class TelemetryTextBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("telemetry_text_bridge_node")
        self.declare_parameter("enable_inbound", True)
        self.declare_parameter("enable_outbound", True)
        self.declare_parameter("bind_host", "0.0.0.0")
        self.declare_parameter("bind_port", 52001)
        self.declare_parameter("publish_period_sec", 1.0)
        self.declare_parameter("solar_remote_host", "192.168.50.21")
        self.declare_parameter("solar_remote_port", 52002)
        self.declare_parameter("chase_remote_host", "192.168.50.22")
        self.declare_parameter("chase_remote_port", 52003)
        self.declare_parameter("send_to_solar", True)
        self.declare_parameter("send_to_chase", True)
        self.declare_parameter("prefer_direct_distance", False)
        self.declare_parameter("speed_filter_tau_sec", 0.6)
        self.declare_parameter("speed_max_kmh", 130.0)
        self.declare_parameter("speed_max_accel_kmhps", 12.0)
        self.declare_parameter("speed_max_decel_kmhps", 20.0)
        self.declare_parameter("distance_max_rate_kmps", 0.06)
        self.declare_parameter("distance_max_backtrack_km", 0.02)
        self.declare_parameter("battery_filter_tau_sec", 1.0)
        self.declare_parameter("wind_filter_tau_sec", 1.0)
        self.declare_parameter("headwind_filter_tau_sec", 0.8)
        self.declare_parameter("max_abs_headwind_ms", 25.0)
        self.declare_parameter("timestamp_required", True)
        self.declare_parameter("max_packet_age_sec", 5.0)
        self.declare_parameter("max_future_skew_sec", 2.0)
        self.declare_parameter("max_out_of_order_sec", 0.0)
        # A non-empty string sentinel avoids ROS 2 interpreting [] as BYTE_ARRAY.
        self.declare_parameter("allowed_solar_hosts", [""])
        self.declare_parameter("allowed_chase_hosts", [""])
        self.declare_parameter("safe_command_timeout_sec", 1.0)
        self.declare_parameter("command_ttl_sec", 2.0)

        self.enable_inbound = bool(self.get_parameter("enable_inbound").value)
        self.enable_outbound = bool(self.get_parameter("enable_outbound").value)
        self.publish_period_sec = max(0.1, float(self.get_parameter("publish_period_sec").value))
        self.prefer_direct_distance = bool(self.get_parameter("prefer_direct_distance").value)
        self.max_abs_headwind_ms = max(0.0, float(self.get_parameter("max_abs_headwind_ms").value))
        self.timestamp_required = bool(self.get_parameter("timestamp_required").value)
        self.max_packet_age_sec = max(0.0, float(self.get_parameter("max_packet_age_sec").value))
        self.max_future_skew_sec = max(0.0, float(self.get_parameter("max_future_skew_sec").value))
        self.max_out_of_order_sec = max(0.0, float(self.get_parameter("max_out_of_order_sec").value))
        self.allowed_hosts = {
            "solar": {
                str(value) for value in self.get_parameter("allowed_solar_hosts").value if str(value)
            },
            "chase": {
                str(value) for value in self.get_parameter("allowed_chase_hosts").value if str(value)
            },
        }
        self.safe_command_timeout_sec = max(0.1, float(self.get_parameter("safe_command_timeout_sec").value))
        self.command_ttl_sec = max(0.1, float(self.get_parameter("command_ttl_sec").value))
        self.last_source_unix = {"solar": None, "chase": None}

        self.speed_filter = RobustScalarFilter(
            tau_sec=float(self.get_parameter("speed_filter_tau_sec").value),
            min_value=0.0,
            max_value=float(self.get_parameter("speed_max_kmh").value),
            rise_rate=float(self.get_parameter("speed_max_accel_kmhps").value),
            fall_rate=float(self.get_parameter("speed_max_decel_kmhps").value),
            initial_value=0.0,
        )
        self.soc_filter = RobustScalarFilter(tau_sec=float(self.get_parameter("battery_filter_tau_sec").value), min_value=0.0, max_value=1.0)
        self.tb_filter = RobustScalarFilter(tau_sec=float(self.get_parameter("battery_filter_tau_sec").value), min_value=-40.0, max_value=120.0)
        self.i_filter = RobustScalarFilter(tau_sec=float(self.get_parameter("battery_filter_tau_sec").value))
        self.v_filter = RobustScalarFilter(tau_sec=float(self.get_parameter("battery_filter_tau_sec").value), min_value=0.0, max_value=1000.0)
        self.wind_filter = RobustScalarFilter(tau_sec=float(self.get_parameter("wind_filter_tau_sec").value))
        self.headwind_filter = RobustScalarFilter(
            tau_sec=float(self.get_parameter("headwind_filter_tau_sec").value),
            min_value=-self.max_abs_headwind_ms,
            max_value=self.max_abs_headwind_ms,
        )

        self.pub_raw_solar = self.create_publisher(String, "/telemetry/raw_solar", 10)
        self.pub_raw_chase = self.create_publisher(String, "/telemetry/raw_chase", 10)
        self.pub_vehicle_speed = self.create_publisher(Float32, "/vehicle/speed_kmh", 10)
        self.pub_vehicle_soc = self.create_publisher(Float32, "/vehicle/batt_soc", 10)
        self.pub_vehicle_tb = self.create_publisher(Float32, "/vehicle/batt_temp_c", 10)
        self.pub_vehicle_i = self.create_publisher(Float32, "/vehicle/batt_current_a", 10)
        self.pub_vehicle_v = self.create_publisher(Float32, "/vehicle/batt_voltage_v", 10)
        self.pub_vehicle_solar = self.create_publisher(Float32, "/vehicle/solar_power_w", 10)
        self.pub_vehicle_alt = self.create_publisher(Float32, "/vehicle/altitude_m", 10)
        self.pub_vehicle_s = self.create_publisher(Float32, "/vehicle/s_km_direct", 10)
        self.pub_vehicle_gps = self.create_publisher(NavSatFix, "/vehicle/gps", 10)
        self.pub_chase_gps = self.create_publisher(NavSatFix, "/chase/gps", 10)
        self.pub_chase_alt = self.create_publisher(Float32, "/chase/altitude_m", 10)
        self.pub_headwind = self.create_publisher(Float32, "/weather/headwind_meas_ms", 10)
        self.pub_wind_speed = self.create_publisher(Float32, "/weather/wind_speed_ms", 10)
        self.pub_wind_dir = self.create_publisher(Float32, "/weather/wind_dir_deg", 10)
        self.pub_course_dir = self.create_publisher(Float32, "/weather/course_deg", 10)
        self.pub_status = self.create_publisher(String, "/telemetry/bridge_status", 10)
        self.pub_solar_source_time = self.create_publisher(Float64, "/telemetry/solar_source_ts_unix", 10)
        self.pub_chase_source_time = self.create_publisher(Float64, "/telemetry/chase_source_ts_unix", 10)

        self.sock = None
        if self.enable_inbound:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind((str(self.get_parameter("bind_host").value), int(self.get_parameter("bind_port").value)))
            self.sock.setblocking(False)
        self.tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if self.enable_outbound else None

        self.solar_remote = (str(self.get_parameter("solar_remote_host").value), int(self.get_parameter("solar_remote_port").value))
        self.chase_remote = (str(self.get_parameter("chase_remote_host").value), int(self.get_parameter("chase_remote_port").value))
        self.send_to_solar = bool(self.get_parameter("send_to_solar").value)
        self.send_to_chase = bool(self.get_parameter("send_to_chase").value)

        self.outbound_state = {
            "speed_cmd_kmh": 0.0,
            "upper_speed_cmd_kmh": 0.0,
            "drive_mode": "stop",
            "speed_meas_kmh": math.nan,
            "soc": math.nan,
            "s_km": math.nan,
            "command_permit": False,
            "race_state": "PREFLIGHT",
        }
        self.last_safe_command_time = None
        self.session_id = str(uuid.uuid4())
        self.sequence = 0
        self.create_subscription(Float32, "/vehicle/speed_cmd_kmh", self._on_safe_speed, 10)
        self.create_subscription(String, "/vehicle/drive_mode_cmd", lambda msg: self._set_outbound("drive_mode", str(msg.data)), 10)
        self.create_subscription(Bool, "/system/command_permit", lambda msg: self._set_outbound("command_permit", bool(msg.data)), 10)
        self.create_subscription(String, "/system/race_state", lambda msg: self._set_outbound("race_state", str(msg.data)), 10)
        self.create_subscription(Float32, "/vehicle/speed_kmh", lambda msg: self._set_outbound("speed_meas_kmh", float(msg.data)), 10)
        self.create_subscription(Float32, "/vehicle/batt_soc", lambda msg: self._set_outbound("soc", float(msg.data)), 10)
        self.create_subscription(Float32, "/vehicle/s_km", lambda msg: self._set_outbound("s_km", float(msg.data)), 10)

        self.rx_timer = self.create_timer(0.05, self._poll_socket)
        self.tx_timer = self.create_timer(self.publish_period_sec, self._send_outbound)
        self.get_logger().info("TelemetryTextBridgeNode started.")

    def _set_outbound(self, key: str, value) -> None:
        self.outbound_state[key] = value

    def _on_safe_speed(self, msg: Float32) -> None:
        self.outbound_state["speed_cmd_kmh"] = float(msg.data)
        self.last_safe_command_time = time.monotonic()

    def _poll_socket(self) -> None:
        if self.sock is None:
            return
        while True:
            try:
                data, addr = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            except Exception:
                break
            text = data.decode("utf-8", errors="replace")
            payload = parse_text_payload(text)
            if not payload:
                continue
            payload_type = str(payload.get("type", "")).lower()
            if payload_type not in {"solar_state", "vehicle_state", "chase_state"}:
                self.pub_status.publish(String(data=f"rejected reason=unsupported_type type={payload_type!r}"))
                continue
            source = "chase" if payload_type == "chase_state" else "solar"
            if self.allowed_hosts[source] and str(addr[0]) not in self.allowed_hosts[source]:
                self.pub_status.publish(String(data=f"rejected source={source} reason=host_not_allowed host={addr[0]}"))
                continue
            validation = validate_source_timestamp(
                payload,
                now_unix=time.time(),
                last_source_unix=self.last_source_unix[source],
                required=self.timestamp_required,
                max_age_sec=self.max_packet_age_sec,
                max_future_skew_sec=self.max_future_skew_sec,
                max_out_of_order_sec=self.max_out_of_order_sec,
            )
            if not validation.accepted:
                self.pub_status.publish(String(data=f"rejected source={source} reason={validation.reason}"))
                continue
            if validation.source_unix is not None:
                self.last_source_unix[source] = validation.source_unix
                pub = self.pub_chase_source_time if source == "chase" else self.pub_solar_source_time
                pub.publish(Float64(data=validation.source_unix))

            if source == "chase":
                self.pub_raw_chase.publish(String(data=text))
                self._handle_chase_payload(payload, validation.source_unix)
            else:
                self.pub_raw_solar.publish(String(data=text))
                self._handle_vehicle_payload(payload, validation.source_unix)

    def _publish_gps(self, pub, lat: float | None, lon: float | None, alt: float | None, source_unix: float | None) -> None:
        if lat is None or lon is None:
            return
        msg = NavSatFix()
        if source_unix is None:
            msg.header.stamp = self.get_clock().now().to_msg()
        else:
            nanoseconds = max(0, int(source_unix * 1.0e9))
            msg.header.stamp.sec = nanoseconds // 1_000_000_000
            msg.header.stamp.nanosec = nanoseconds % 1_000_000_000
        msg.latitude = float(lat)
        msg.longitude = float(lon)
        msg.altitude = float(alt) if alt is not None else 0.0
        pub.publish(msg)

    def _handle_vehicle_payload(self, payload: dict, source_unix: float | None) -> None:
        now = time.monotonic()
        speed = _safe_float(payload, "speed_kmh", "vehicle_speed_kmh")
        soc = _safe_float(payload, "soc", "batt_soc")
        tb = _safe_float(payload, "batt_temp_c", "tb_c")
        current = _safe_float(payload, "batt_current_a", "current_a")
        voltage = _safe_float(payload, "batt_voltage_v", "voltage_v")
        solar = _safe_float(payload, "solar_power_w", "pv_w")
        s_km = _safe_float(payload, "s_km", "distance_km")
        lat = _safe_float(payload, "lat", "latitude")
        lon = _safe_float(payload, "lon", "longitude")
        alt = _safe_float(payload, "alt_m", "altitude_m")
        wind_speed = _safe_float(payload, "wind_speed_ms", "wind_ms")
        wind_dir = _safe_float(payload, "wind_dir_deg")
        course_deg = _safe_float(payload, "course_deg", "heading_deg")
        headwind = headwind_component_ms(payload)

        if speed is not None:
            self.pub_vehicle_speed.publish(Float32(data=float(self.speed_filter.update(speed, now=now))))
        if soc is not None:
            self.pub_vehicle_soc.publish(Float32(data=float(self.soc_filter.update(soc, now=now))))
        if tb is not None:
            self.pub_vehicle_tb.publish(Float32(data=float(self.tb_filter.update(tb, now=now))))
        if current is not None:
            self.pub_vehicle_i.publish(Float32(data=float(self.i_filter.update(current, now=now))))
        if voltage is not None:
            self.pub_vehicle_v.publish(Float32(data=float(self.v_filter.update(voltage, now=now))))
        if solar is not None:
            self.pub_vehicle_solar.publish(Float32(data=float(solar)))
        if alt is not None:
            self.pub_vehicle_alt.publish(Float32(data=float(alt)))
        if self.prefer_direct_distance and s_km is not None:
            self.pub_vehicle_s.publish(Float32(data=float(s_km)))
        self._publish_gps(self.pub_vehicle_gps, lat, lon, alt, source_unix)
        self._publish_weather(payload, wind_speed, wind_dir, course_deg, headwind, now)

    def _handle_chase_payload(self, payload: dict, source_unix: float | None) -> None:
        now = time.monotonic()
        lat = _safe_float(payload, "lat", "latitude")
        lon = _safe_float(payload, "lon", "longitude")
        alt = _safe_float(payload, "alt_m", "altitude_m")
        wind_speed = _safe_float(payload, "wind_speed_ms", "wind_ms")
        wind_dir = _safe_float(payload, "wind_dir_deg")
        course_deg = _safe_float(payload, "course_deg", "heading_deg")
        headwind = headwind_component_ms(payload)
        self._publish_gps(self.pub_chase_gps, lat, lon, alt, source_unix)
        if alt is not None:
            self.pub_chase_alt.publish(Float32(data=float(alt)))
        self._publish_weather(payload, wind_speed, wind_dir, course_deg, headwind, now)

    def _publish_weather(self, payload: dict, wind_speed, wind_dir, course_deg, headwind, now: float) -> None:
        if wind_speed is not None:
            self.pub_wind_speed.publish(Float32(data=float(self.wind_filter.update(wind_speed, now=now))))
        if wind_dir is not None:
            self.pub_wind_dir.publish(Float32(data=float(wind_dir)))
        if course_deg is not None:
            self.pub_course_dir.publish(Float32(data=float(course_deg)))
        if headwind is not None:
            filtered = self.headwind_filter.update(headwind, now=now)
            self.pub_headwind.publish(Float32(data=float(filtered)))
            self.pub_status.publish(String(data=f"headwind_ms={filtered:.2f} type={payload.get('type', 'vehicle_state')}"))

    def _send_payload(self, addr: tuple[str, int], payload: dict) -> None:
        if self.tx_sock is None:
            return
        try:
            self.tx_sock.sendto(json.dumps(payload, ensure_ascii=False).encode("utf-8"), addr)
        except Exception:
            return

    def _send_outbound(self) -> None:
        if not self.enable_outbound:
            return
        now_unix = time.time()
        now_mono = time.monotonic()
        safe_fresh = self.last_safe_command_time is not None and now_mono - self.last_safe_command_time <= self.safe_command_timeout_sec
        command_valid = bool(self.outbound_state["command_permit"] and safe_fresh)
        speed_cmd = float(self.outbound_state["speed_cmd_kmh"]) if command_valid else 0.0
        drive_mode = str(self.outbound_state["drive_mode"]) if command_valid else "stop"
        self.sequence += 1
        payload = {
            "type": "planner_command",
            "protocol_version": 2,
            "session_id": self.session_id,
            "sequence": self.sequence,
            "ts_unix": now_unix,
            "expires_at_unix": now_unix + self.command_ttl_sec,
            "timestamp_utc": utc_iso_now(),
            "planner": {
                "speed_cmd_kmh": speed_cmd,
                "upper_speed_cmd_kmh": speed_cmd,
                "drive_mode": drive_mode,
                "command_valid": command_valid,
                "race_state": self.outbound_state["race_state"],
                "advisory_only": True,
            },
            "vehicle": {
                "speed_kmh": self.outbound_state["speed_meas_kmh"],
                "soc": self.outbound_state["soc"],
                "s_km": self.outbound_state["s_km"],
            },
        }
        if self.send_to_solar:
            self._send_payload(self.solar_remote, payload)
        if self.send_to_chase:
            self._send_payload(self.chase_remote, payload)


def main() -> None:
    rclpy.init()
    node = TelemetryTextBridgeNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
