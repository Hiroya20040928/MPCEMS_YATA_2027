from __future__ import annotations

import math

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32, Float32MultiArray, String

from .solar_autocal_logic import daytime_stationary_aux_estimate


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(float(lo), min(float(hi), float(value)))


class SolarAutocalNode(Node):
    def __init__(self) -> None:
        super().__init__("solar_autocal_node")
        self.declare_parameter("publish_period_sec", 30.0)
        self.declare_parameter("stationary_speed_kmh", 2.0)
        self.declare_parameter("drive_speed_kmh", 25.0)
        self.declare_parameter("day_ghi_threshold", 150.0)
        self.declare_parameter("alpha", 0.2)
        self.declare_parameter("solar_gain_init", 1.0)
        self.declare_parameter("drive_power_gain_init", 1.0)
        self.declare_parameter("aux_power_w_init", 8.0)
        self.declare_parameter("solar_gain_min", 0.5)
        self.declare_parameter("solar_gain_max", 1.5)
        self.declare_parameter("drive_power_gain_min", 0.7)
        self.declare_parameter("drive_power_gain_max", 1.4)
        self.declare_parameter("aux_power_w_min", 0.0)
        self.declare_parameter("aux_power_w_max", 300.0)

        self.period = max(1.0, float(self.get_parameter("publish_period_sec").value))
        self.stationary_speed = float(self.get_parameter("stationary_speed_kmh").value)
        self.drive_speed = float(self.get_parameter("drive_speed_kmh").value)
        self.day_ghi = float(self.get_parameter("day_ghi_threshold").value)
        self.alpha = _clamp(float(self.get_parameter("alpha").value), 0.01, 1.0)
        self.solar_gain = float(self.get_parameter("solar_gain_init").value)
        self.drive_gain = float(self.get_parameter("drive_power_gain_init").value)
        self.aux_power = float(self.get_parameter("aux_power_w_init").value)
        self.solar_gain_min = float(self.get_parameter("solar_gain_min").value)
        self.solar_gain_max = float(self.get_parameter("solar_gain_max").value)
        self.drive_gain_min = float(self.get_parameter("drive_power_gain_min").value)
        self.drive_gain_max = float(self.get_parameter("drive_power_gain_max").value)
        self.aux_min = float(self.get_parameter("aux_power_w_min").value)
        self.aux_max = float(self.get_parameter("aux_power_w_max").value)

        self.speed_kmh = math.nan
        self.pack_power_w = math.nan
        self.solar_obs_w = math.nan
        self.ghi = math.nan
        self.pred_solar_w = math.nan
        self.pred_pack_w = math.nan

        self.pub_solar = self.create_publisher(Float32, "/calib/solar_gain", 10)
        self.pub_drive = self.create_publisher(Float32, "/calib/drive_power_gain", 10)
        self.pub_aux = self.create_publisher(Float32, "/calib/aux_power_w", 10)
        self.pub_status = self.create_publisher(String, "/calib/status", 10)

        self.create_subscription(Float32, "/vehicle/speed_kmh", self._on_speed, 10)
        self.create_subscription(Float32, "/vehicle/batt_current_a", self._on_current, 10)
        self.create_subscription(Float32, "/vehicle/batt_voltage_v", self._on_voltage, 10)
        self.create_subscription(Float32, "/vehicle/solar_power_w", self._on_solar, 10)
        self.create_subscription(Float32MultiArray, "/planner/env", self._on_env, 10)
        self.create_subscription(Float32MultiArray, "/planner/metrics", self._on_metrics, 10)

        self._latest_current_a = math.nan
        self._latest_voltage_v = math.nan
        self.timer = self.create_timer(self.period, self._step)
        self.get_logger().info("SolarAutocalNode started.")

    def _on_speed(self, msg: Float32) -> None:
        self.speed_kmh = float(msg.data)

    def _on_current(self, msg: Float32) -> None:
        self._latest_current_a = float(msg.data)
        if math.isfinite(self._latest_voltage_v):
            self.pack_power_w = self._latest_current_a * self._latest_voltage_v

    def _on_voltage(self, msg: Float32) -> None:
        self._latest_voltage_v = float(msg.data)
        if math.isfinite(self._latest_current_a):
            self.pack_power_w = self._latest_current_a * self._latest_voltage_v

    def _on_solar(self, msg: Float32) -> None:
        self.solar_obs_w = float(msg.data)

    def _on_env(self, msg: Float32MultiArray) -> None:
        data = list(msg.data)
        if len(data) >= 1:
            self.ghi = float(data[0])

    def _on_metrics(self, msg: Float32MultiArray) -> None:
        data = list(msg.data)
        if len(data) >= 6:
            self.pred_solar_w = float(data[5])
        if len(data) >= 9:
            self.pred_pack_w = float(data[8])

    def _ema(self, current: float, estimate: float, lo: float, hi: float) -> float:
        blended = (1.0 - self.alpha) * float(current) + self.alpha * float(estimate)
        return _clamp(blended, lo, hi)

    def _step(self) -> None:
        # The team switches auxiliaries off at night, so a night stationary
        # sample is not an estimate of the daytime auxiliary load.  At a
        # daytime stop P_pack = P_aux - P_pv, hence P_aux = P_pack + P_pv.
        aux_estimate = daytime_stationary_aux_estimate(
            ghi_wm2=self.ghi,
            day_ghi_threshold_wm2=self.day_ghi,
            speed_kmh=self.speed_kmh,
            stationary_speed_kmh=self.stationary_speed,
            pack_power_w=self.pack_power_w,
            solar_power_w=self.solar_obs_w,
        )
        if aux_estimate is not None:
            self.aux_power = self._ema(self.aux_power, aux_estimate, self.aux_min, self.aux_max)

        if (
            math.isfinite(self.ghi)
            and self.ghi >= self.day_ghi
            and math.isfinite(self.solar_obs_w)
            and math.isfinite(self.pred_solar_w)
            and abs(self.pred_solar_w) >= 20.0
        ):
            gain_est = self.solar_obs_w / self.pred_solar_w
            self.solar_gain = self._ema(self.solar_gain, gain_est, self.solar_gain_min, self.solar_gain_max)

        if (
            math.isfinite(self.speed_kmh)
            and self.speed_kmh >= self.drive_speed
            and math.isfinite(self.pack_power_w)
            and math.isfinite(self.pred_pack_w)
            and abs(self.pred_pack_w) >= 50.0
            and self.pack_power_w > 0.0
        ):
            gain_est = self.pack_power_w / max(1.0, self.pred_pack_w)
            self.drive_gain = self._ema(self.drive_gain, gain_est, self.drive_gain_min, self.drive_gain_max)

        self.pub_solar.publish(Float32(data=float(self.solar_gain)))
        self.pub_drive.publish(Float32(data=float(self.drive_gain)))
        self.pub_aux.publish(Float32(data=float(self.aux_power)))
        status = (
            f"solar_gain={self.solar_gain:.3f} "
            f"drive_power_gain={self.drive_gain:.3f} "
            f"aux_power_w={self.aux_power:.1f}"
        )
        self.pub_status.publish(String(data=status))


def main() -> None:
    rclpy.init()
    node = SolarAutocalNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
