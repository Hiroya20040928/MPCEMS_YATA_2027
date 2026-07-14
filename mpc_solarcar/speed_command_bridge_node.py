from __future__ import annotations

import json
import socket
import time

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32, String

from .signal_utils import SmoothRateLimiter
from .telemetry_protocol import utc_iso_now


class SpeedCommandBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("speed_command_bridge_node")
        self.declare_parameter("output_speed_topic", "/vehicle/speed_cmd_kmh")
        self.declare_parameter("output_drive_mode_topic", "/vehicle/drive_mode_cmd")
        self.declare_parameter("udp_enabled", False)
        self.declare_parameter("udp_host", "127.0.0.1")
        self.declare_parameter("udp_port", 50050)
        self.declare_parameter("publish_rate_hz", 5.0)
        self.declare_parameter("input_timeout_sec", 3.0)
        self.declare_parameter("safe_speed_kmh", 0.0)
        self.declare_parameter("startup_hold_sec", 2.0)
        self.declare_parameter("filter_tau_sec", 1.0)
        self.declare_parameter("accel_limit_kmhps", 1.2)
        self.declare_parameter("decel_limit_kmhps", 3.5)
        self.declare_parameter("speed_deadband_kmh", 0.1)
        self.declare_parameter("speed_quantize_step_kmh", 0.1)
        self.declare_parameter("max_output_speed_kmh", 120.0)
        self.declare_parameter("drive_mode_min_hold_sec", 5.0)

        self.output_speed_topic = str(self.get_parameter("output_speed_topic").value)
        self.output_drive_mode_topic = str(self.get_parameter("output_drive_mode_topic").value)
        self.udp_enabled = bool(self.get_parameter("udp_enabled").value)
        self.udp_host = str(self.get_parameter("udp_host").value)
        self.udp_port = int(self.get_parameter("udp_port").value)
        self.publish_rate_hz = max(1.0, float(self.get_parameter("publish_rate_hz").value))
        self.input_timeout_sec = max(0.1, float(self.get_parameter("input_timeout_sec").value))
        self.safe_speed_kmh = float(self.get_parameter("safe_speed_kmh").value)
        self.startup_hold_sec = max(0.0, float(self.get_parameter("startup_hold_sec").value))
        self.drive_mode_min_hold_sec = max(0.0, float(self.get_parameter("drive_mode_min_hold_sec").value))

        self.limiter = SmoothRateLimiter(
            min_value=0.0,
            max_value=float(self.get_parameter("max_output_speed_kmh").value),
            tau_sec=float(self.get_parameter("filter_tau_sec").value),
            rise_rate=float(self.get_parameter("accel_limit_kmhps").value),
            fall_rate=float(self.get_parameter("decel_limit_kmhps").value),
            deadband=float(self.get_parameter("speed_deadband_kmh").value),
            quantize_step=float(self.get_parameter("speed_quantize_step_kmh").value),
            initial_value=self.safe_speed_kmh,
        )
        self.limiter.reset(self.safe_speed_kmh)

        self.speed_pub = self.create_publisher(Float32, self.output_speed_topic, 10)
        self.mode_pub = self.create_publisher(String, self.output_drive_mode_topic, 10)
        self.create_subscription(Float32, "/planner/speed_cmd", self._on_speed_cmd, 10)
        self.create_subscription(Float32, "/planner/upper_speed_cmd", self._on_upper_speed_cmd, 10)
        self.create_subscription(String, "/planner/drive_mode", self._on_drive_mode, 10)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if self.udp_enabled else None
        self.start_time = time.monotonic()
        self.last_input_time = None
        self.last_speed_cmd = self.safe_speed_kmh
        self.last_upper_speed_cmd = self.safe_speed_kmh
        self.last_drive_mode = "stop"
        self.applied_drive_mode = "stop"
        self.last_drive_mode_change = self.start_time
        self.last_udp_error_log_time = float("-inf")
        self.timer = self.create_timer(1.0 / self.publish_rate_hz, self._step)
        self.get_logger().info("SpeedCommandBridgeNode started.")

    def _on_speed_cmd(self, msg: Float32) -> None:
        self.last_speed_cmd = float(msg.data)
        self.last_input_time = time.monotonic()

    def _on_upper_speed_cmd(self, msg: Float32) -> None:
        self.last_upper_speed_cmd = float(msg.data)

    def _on_drive_mode(self, msg: String) -> None:
        self.last_drive_mode = str(msg.data or "stop")
        self.last_input_time = time.monotonic()

    def _step(self) -> None:
        now = time.monotonic()
        speed_target = self.safe_speed_kmh
        if (now - self.start_time) >= self.startup_hold_sec and self.last_input_time is not None and (now - self.last_input_time) <= self.input_timeout_sec:
            speed_target = self.last_speed_cmd
        speed_out = float(self.limiter.update(speed_target, now=now))

        if self.last_drive_mode != self.applied_drive_mode and (now - self.last_drive_mode_change) >= self.drive_mode_min_hold_sec:
            self.applied_drive_mode = self.last_drive_mode
            self.last_drive_mode_change = now

        self.speed_pub.publish(Float32(data=speed_out))
        self.mode_pub.publish(String(data=self.applied_drive_mode))
        if self.sock is not None:
            payload = {
                "type": "planner_command",
                "ts_unix": time.time(),
                "timestamp_utc": utc_iso_now(),
                "planner": {
                    "speed_cmd_kmh": speed_out,
                    "upper_speed_cmd_kmh": self.last_upper_speed_cmd,
                    "drive_mode": self.applied_drive_mode,
                },
            }
            try:
                self.sock.sendto(json.dumps(payload, ensure_ascii=False).encode("utf-8"), (self.udp_host, self.udp_port))
            except OSError as exc:
                if (now - self.last_udp_error_log_time) >= 5.0:
                    self.get_logger().error(
                        f"Planner command UDP send failed to {self.udp_host}:{self.udp_port}: {exc}"
                    )
                    self.last_udp_error_log_time = now


def main() -> None:
    rclpy.init()
    node = SpeedCommandBridgeNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
