from __future__ import annotations

from pathlib import Path

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import NavSatFix
from std_msgs.msg import String

from .solar_profile import get_path, get_section, load_profile
from .weather_utils import fetch_openmeteo_forecast, write_forecast_csv


class WeatherFetchNode(Node):
    def __init__(self) -> None:
        super().__init__("weather_fetch_node")
        self.declare_parameter("profile_yaml", "")
        self.declare_parameter("output_csv", "")
        self.declare_parameter("raw_forecast_csv", "")
        self.declare_parameter("gps_topic", "/chase/gps")
        self.declare_parameter("fetch_period_sec", 3600.0)
        self.declare_parameter("forecast_days", 3)
        self.declare_parameter("step_minutes", 10)
        self.declare_parameter("timezone_name", "Australia/Darwin")
        self.declare_parameter("fallback_latitude", -12.4634)
        self.declare_parameter("fallback_longitude", 130.8456)
        self.declare_parameter("tcell_gain", 0.03)

        profile_yaml = str(self.get_parameter("profile_yaml").value or "").strip()
        if profile_yaml:
            profile_path, cfg = load_profile(profile_yaml)
            runtime_cfg = get_section(cfg, "runtime")
            live_cfg = get_section(cfg, "live")
            weather_cfg = get_section(live_cfg, "weather")
            if not self.get_parameter("output_csv").value:
                self.set_parameters(
                    [
                        rclpy.parameter.Parameter("output_csv", value=get_path(cfg, profile_path, "forecast_csv")),
                        rclpy.parameter.Parameter(
                            "raw_forecast_csv",
                            value=str(weather_cfg.get("raw_forecast_csv", "") or ""),
                        ),
                        rclpy.parameter.Parameter(
                            "gps_topic",
                            value=str(weather_cfg.get("gps_topic", "/chase/gps")),
                        ),
                        rclpy.parameter.Parameter(
                            "fetch_period_sec",
                            value=float(weather_cfg.get("fetch_period_sec", 3600.0)),
                        ),
                        rclpy.parameter.Parameter(
                            "forecast_days",
                            value=int(weather_cfg.get("forecast_days", 3)),
                        ),
                        rclpy.parameter.Parameter(
                            "step_minutes",
                            value=int(weather_cfg.get("step_minutes", 10)),
                        ),
                        rclpy.parameter.Parameter(
                            "timezone_name",
                            value=str(
                                weather_cfg.get(
                                    "timezone_name",
                                    live_cfg.get("forecast_time_tz", runtime_cfg.get("forecast_time_tz", "Australia/Darwin")),
                                )
                            ),
                        ),
                        rclpy.parameter.Parameter(
                            "fallback_latitude",
                            value=float(weather_cfg.get("fallback_latitude", -12.4634)),
                        ),
                        rclpy.parameter.Parameter(
                            "fallback_longitude",
                            value=float(weather_cfg.get("fallback_longitude", 130.8456)),
                        ),
                        rclpy.parameter.Parameter(
                            "tcell_gain",
                            value=float(weather_cfg.get("tcell_gain", 0.03)),
                        ),
                    ]
                )

        raw_out = str(self.get_parameter("raw_forecast_csv").value or "").strip()
        self.output_csv = Path(str(self.get_parameter("output_csv").value or "")).expanduser()
        self.raw_forecast_csv = Path(raw_out).expanduser() if raw_out else None
        self.gps_topic = str(self.get_parameter("gps_topic").value)
        self.fetch_period_sec = max(60.0, float(self.get_parameter("fetch_period_sec").value))
        self.forecast_days = max(1, int(self.get_parameter("forecast_days").value))
        self.step_minutes = max(1, int(self.get_parameter("step_minutes").value))
        self.timezone_name = str(self.get_parameter("timezone_name").value or "Australia/Darwin")
        self.fallback_lat = float(self.get_parameter("fallback_latitude").value)
        self.fallback_lon = float(self.get_parameter("fallback_longitude").value)
        self.tcell_gain = float(self.get_parameter("tcell_gain").value)

        self.latest_lat = None
        self.latest_lon = None
        self.pub_status = self.create_publisher(String, "/weather/fetch_status", 10)
        self.create_subscription(NavSatFix, self.gps_topic, self._on_gps, 10)
        self.timer = self.create_timer(self.fetch_period_sec, self._fetch_once)
        self.get_logger().info(f"WeatherFetchNode started: gps_topic={self.gps_topic} -> {self.output_csv}")
        self._fetch_once()

    def _on_gps(self, msg: NavSatFix) -> None:
        try:
            self.latest_lat = float(msg.latitude)
            self.latest_lon = float(msg.longitude)
        except Exception:
            return

    def _fetch_once(self) -> None:
        lat = self.latest_lat if self.latest_lat is not None else self.fallback_lat
        lon = self.latest_lon if self.latest_lon is not None else self.fallback_lon
        try:
            df = fetch_openmeteo_forecast(
                lat,
                lon,
                timezone_name=self.timezone_name,
                forecast_days=self.forecast_days,
                step_minutes=self.step_minutes,
                tcell_gain=self.tcell_gain,
            )
            write_forecast_csv(df, self.output_csv)
            if self.raw_forecast_csv:
                raw_path = self.raw_forecast_csv
                if not raw_path.is_absolute():
                    raw_path = (self.output_csv.parent / raw_path).resolve()
                write_forecast_csv(df, raw_path)
            status = f"ok lat={lat:.5f} lon={lon:.5f} rows={len(df)} out={self.output_csv}"
            self.pub_status.publish(String(data=status))
            self.get_logger().info(status)
        except Exception as exc:
            status = f"error weather fetch failed: {exc}"
            self.pub_status.publish(String(data=status))
            self.get_logger().error(status)


def main() -> None:
    rclpy.init()
    node = WeatherFetchNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

