from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger

from .race_supervisor_logic import RaceSupervisor
from .route_progress import haversine_m
from .schedule_utils import DriveSchedule
from .virtual_clock import VirtualUtcClock


class RaceSupervisorNode(Node):
    def __init__(self) -> None:
        super().__init__("race_supervisor_node")
        self.declare_parameter("route_waypoints_csv", "")
        self.declare_parameter("drive_schedule_yaml", "")
        self.declare_parameter("stop_yaml", "")
        self.declare_parameter("race_km", 3035.5)
        self.declare_parameter("start_speed_kmh", 3.0)
        self.declare_parameter("start_hold_sec", 3.0)
        self.declare_parameter("start_radius_m", 150.0)
        self.declare_parameter("auto_arm_after_preflight", False)
        self.declare_parameter("telemetry_timeout_sec", 2.0)
        self.declare_parameter("virtual_time_topic", "")
        self.virtual_clock = VirtualUtcClock()
        self.supervisor = RaceSupervisor(
            start_speed_kmh=float(self.get_parameter("start_speed_kmh").value),
            start_hold_sec=float(self.get_parameter("start_hold_sec").value),
            start_radius_m=float(self.get_parameter("start_radius_m").value),
        )
        self.race_km = float(self.get_parameter("race_km").value)
        self.auto_arm = bool(self.get_parameter("auto_arm_after_preflight").value)
        self.telemetry_timeout_sec = max(0.1, float(self.get_parameter("telemetry_timeout_sec").value))
        self.preflight = "STARTING"
        self.speed_kmh = math.nan
        self.progress_km = 0.0
        self.gps = None
        self.last_speed_time = None
        self.last_gps_time = None
        self.start_lat = math.nan
        self.start_lon = math.nan
        schedule_path = str(self.get_parameter("drive_schedule_yaml").value or "")
        self.schedule = DriveSchedule.from_yaml(schedule_path) if Path(schedule_path).is_file() else None
        self.stops = self._load_stops(str(self.get_parameter("stop_yaml").value or ""))
        self.next_stop = 0
        self.stop_until_sec = 0.0
        route_path = Path(str(self.get_parameter("route_waypoints_csv").value or ""))
        if route_path.is_file():
            route = pd.read_csv(route_path)
            if len(route) and {"lat", "lon"}.issubset(route.columns):
                self.start_lat = float(route.iloc[0]["lat"])
                self.start_lon = float(route.iloc[0]["lon"])

        self.pub_state = self.create_publisher(String, "/system/race_state", 10)
        self.pub_permit = self.create_publisher(Bool, "/system/command_permit", 10)
        self.pub_progress = self.create_publisher(Bool, "/system/progress_enabled", 10)
        self.pub_reason = self.create_publisher(String, "/system/race_reason", 10)
        self.create_subscription(String, "/system/state", lambda msg: setattr(self, "preflight", str(msg.data)), 10)
        self.create_subscription(Float32, "/vehicle/speed_kmh", self._on_speed, 10)
        self.create_subscription(Float32, "/vehicle/s_km", lambda msg: setattr(self, "progress_km", float(msg.data)), 10)
        self.create_subscription(NavSatFix, "/vehicle/gps", self._on_gps, 10)
        virtual_time_topic = str(self.get_parameter("virtual_time_topic").value or "").strip()
        if virtual_time_topic:
            self.create_subscription(
                String,
                virtual_time_topic,
                lambda msg: self.virtual_clock.update(msg.data),
                10,
            )
        self.create_service(Trigger, "/race/arm", self._arm)
        self.create_service(Trigger, "/race/disarm", self._disarm)
        self.create_timer(0.2, self._step)

    @staticmethod
    def _load_stops(raw_path: str) -> list[dict]:
        path = Path(raw_path)
        if not path.is_file():
            return []
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        stops = []
        for item in payload.get("stops", []):
            if not isinstance(item, dict):
                continue
            stops.append({
                "s_km": float(item.get("s_km", item.get("dist_km", 0.0))),
                "dwell_sec": max(0.0, float(item.get("dwell_sec", item.get("duration_sec", 0.0)))),
            })
        return sorted(stops, key=lambda item: item["s_km"])

    def _on_gps(self, msg: NavSatFix) -> None:
        if math.isfinite(msg.latitude) and math.isfinite(msg.longitude):
            self.gps = (float(msg.latitude), float(msg.longitude))
            self.last_gps_time = time.monotonic()

    def _on_speed(self, msg: Float32) -> None:
        self.speed_kmh = float(msg.data)
        self.last_speed_time = time.monotonic()

    def _arm(self, _request, response):
        self.supervisor.arm()
        response.success = True
        response.message = "race supervisor armed; command remains zero until start quorum"
        return response

    def _disarm(self, _request, response):
        self.supervisor.disarm()
        response.success = True
        response.message = "race supervisor disarmed"
        return response

    def _step(self) -> None:
        preflight_ok = self.preflight == "RUNNING"
        if self.auto_arm and preflight_ok and not self.supervisor.armed:
            self.supervisor.arm()
        start_distance = None
        if self.gps is not None and math.isfinite(self.start_lat) and math.isfinite(self.start_lon):
            start_distance = haversine_m(self.gps[0], self.gps[1], self.start_lat, self.start_lon)
        now_sec = time.monotonic()
        while self.next_stop < len(self.stops) and self.progress_km >= self.stops[self.next_stop]["s_km"] - 1.0e-6:
            self.stop_until_sec = max(self.stop_until_sec, now_sec + self.stops[self.next_stop]["dwell_sec"])
            self.next_stop += 1
        schedule_allows = self.schedule.is_drive_time(self.virtual_clock.now()) if self.schedule is not None else False
        schedule_allows = bool(schedule_allows and now_sec >= self.stop_until_sec)
        telemetry_fresh = bool(
            self.last_speed_time is not None
            and self.last_gps_time is not None
            and now_sec - self.last_speed_time <= self.telemetry_timeout_sec
            and now_sec - self.last_gps_time <= self.telemetry_timeout_sec
        )
        result = self.supervisor.update(
            now_sec=now_sec,
            preflight_running=preflight_ok,
            speed_kmh=self.speed_kmh,
            start_distance_m=start_distance,
            telemetry_fresh=telemetry_fresh,
            schedule_allows_drive=schedule_allows,
            finished=self.progress_km >= self.race_km,
        )
        self.pub_state.publish(String(data=result.state))
        self.pub_permit.publish(Bool(data=result.command_permit))
        self.pub_progress.publish(Bool(data=result.progress_enabled))
        self.pub_reason.publish(String(data=result.reason))


def main() -> None:
    rclpy.init()
    node = RaceSupervisorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
