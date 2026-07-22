from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger

from .route_progress import ProgressFusion, project_to_route


class DistanceNode(Node):
    """Fuse wheel speed, route-matched GPS and optional direct odometry.

    Progress is frozen at zero until the race supervisor enables it.  This
    prevents workshop wheel-spin tests from moving the race state.
    """

    def __init__(self):
        super().__init__("distance_node")
        self.declare_parameter("route_waypoints_csv", "")
        self.declare_parameter("max_dt_sec", 2.5)
        self.declare_parameter("publish_rate_hz", 2.0)
        self.declare_parameter("gps_gain", 0.25)
        self.declare_parameter("direct_gain", 0.1)
        self.declare_parameter("max_cross_track_m", 500.0)
        self.declare_parameter("max_backtrack_km", 0.02)
        self.declare_parameter("max_jump_km", 0.5)

        self.max_dt_sec = max(0.1, float(self.get_parameter("max_dt_sec").value))
        publish_rate_hz = max(0.2, float(self.get_parameter("publish_rate_hz").value))
        self.direct_gain = max(0.0, min(1.0, float(self.get_parameter("direct_gain").value)))
        self.fusion = ProgressFusion(
            gps_gain=float(self.get_parameter("gps_gain").value),
            max_cross_track_m=float(self.get_parameter("max_cross_track_m").value),
            max_backtrack_km=float(self.get_parameter("max_backtrack_km").value),
            max_jump_km=float(self.get_parameter("max_jump_km").value),
        )
        self.enabled = False
        self.last_time = None
        self.last_speed = math.nan
        self.route = self._load_route(str(self.get_parameter("route_waypoints_csv").value))

        self.pub_s = self.create_publisher(Float32, "/vehicle/s_km", 10)
        self.pub_status = self.create_publisher(String, "/vehicle/progress_status", 10)
        self.create_subscription(Float32, "/vehicle/speed_kmh", self._on_speed, 10)
        self.create_subscription(NavSatFix, "/vehicle/gps", self._on_gps, 10)
        self.create_subscription(Float32, "/vehicle/s_km_direct", self._on_direct, 10)
        self.create_subscription(Bool, "/system/progress_enabled", self._on_enabled, 10)
        self.create_service(Trigger, "/vehicle/reset_odometry", self._on_reset)
        self.create_timer(1.0 / publish_rate_hz, self._publish)
        self.get_logger().info("DistanceNode started fail-closed; waiting for race progress permit.")

    @staticmethod
    def _load_route(raw_path: str) -> np.ndarray:
        path = Path(raw_path)
        if not path.is_file():
            return np.empty((0, 3), dtype=float)
        frame = pd.read_csv(path)
        distance_col = next(
            (column for column in ("s_km", "dist_km", "route_progress_km") if column in frame.columns),
            "",
        )
        required = {"lat", "lon", distance_col}
        if not required.issubset(frame.columns):
            return np.empty((0, 3), dtype=float)
        values = frame[["lat", "lon", distance_col]].apply(pd.to_numeric, errors="coerce").dropna()
        return values.to_numpy(dtype=float)

    def _on_enabled(self, msg: Bool) -> None:
        next_enabled = bool(msg.data)
        if next_enabled != self.enabled:
            self.last_time = None
            self.last_speed = math.nan
        self.enabled = next_enabled

    def _on_speed(self, msg: Float32) -> None:
        speed = float(msg.data)
        now_sec = self.get_clock().now().nanoseconds / 1e9
        if self.last_time is not None and math.isfinite(self.last_speed) and math.isfinite(speed):
            dt_sec = now_sec - self.last_time
            if 0.0 < dt_sec <= self.max_dt_sec:
                self.fusion.wheel_step(0.5 * (self.last_speed + speed), dt_sec, enabled=self.enabled)
        self.last_time = now_sec
        self.last_speed = speed

    def _on_gps(self, msg: NavSatFix) -> None:
        if not self.enabled or len(self.route) < 2:
            return
        if not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)):
            return
        progress_km, cross_track_m = project_to_route(msg.latitude, msg.longitude, self.route)
        before = self.fusion.progress_km
        after = self.fusion.gps_update(progress_km, cross_track_m, enabled=True)
        disposition = "accepted" if abs(after - before) > 1.0e-12 else "held"
        self.pub_status.publish(String(data=f"gps_{disposition} cross_track_m={cross_track_m:.1f}"))

    def _on_direct(self, msg: Float32) -> None:
        value = float(msg.data)
        if not self.enabled or not math.isfinite(value):
            return
        delta = value - self.fusion.progress_km
        if delta < -self.fusion.max_backtrack_km or abs(delta) > self.fusion.max_jump_km:
            return
        self.fusion.progress_km += self.direct_gain * delta

    def _on_reset(self, _request, response):
        self.fusion.progress_km = 0.0
        self.last_time = None
        self.last_speed = math.nan
        response.success = True
        response.message = "odometry reset to zero"
        return response

    def _publish(self) -> None:
        value = self.fusion.progress_km if self.enabled else 0.0
        self.pub_s.publish(Float32(data=float(value)))


def main():
    rclpy.init()
    node = DistanceNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
