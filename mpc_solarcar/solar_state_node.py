from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32

from .model import Params, SolarCarModel
from .path_utils import resolve_path
from .route_utils import interpolate_profile
from .schedule_utils import DriveSchedule
from .signal_utils import SmoothRateLimiter
from .solar_profile import get_path, get_section, load_profile


class SolarStateNode(Node):
    def __init__(self) -> None:
        super().__init__("solar_state_node")
        self.declare_parameter("profile_yaml", "")
        self.declare_parameter("forecast_csv", "inputs/forecast_10min.csv")
        self.declare_parameter("route_profile_csv", "")
        self.declare_parameter("drive_schedule_yaml", "")
        self.declare_parameter("drive_eff_map", "")
        self.declare_parameter("regen_eff_map", "")
        self.declare_parameter("rint_map", "")
        self.declare_parameter("panel_eff_map", "")
        self.declare_parameter("mppt_eff_map", "")
        self.declare_parameter("drive_map_eco", "")
        self.declare_parameter("drive_map_power", "")
        self.declare_parameter("regen_map_eco", "")
        self.declare_parameter("regen_map_power", "")
        self.declare_parameter("ocv_soc_map", "")
        self.declare_parameter("params_yaml", "")
        self.declare_parameter("forecast_time_mode", "auto")
        self.declare_parameter("forecast_time_tz", "UTC")
        self.declare_parameter("forecast_start_time_utc", "")
        self.declare_parameter("publish_rate_hz", 2.0)
        self.declare_parameter("init_speed_kmh", 45.0)
        self.declare_parameter("soc0", 0.95)
        self.declare_parameter("Tb0", 30.0)
        self.declare_parameter("s0_km", 0.0)
        self.declare_parameter("filter_tau_sec", 1.0)
        self.declare_parameter("accel_limit_kmhps", 1.2)
        self.declare_parameter("decel_limit_kmhps", 3.5)

        profile_yaml = str(self.get_parameter("profile_yaml").value or "").strip()
        if profile_yaml:
            profile_path, cfg = load_profile(profile_yaml)
            sim_cfg = get_section(cfg, "simulation")
            runtime_cfg = get_section(cfg, "runtime")
            self.set_parameters(
                [
                    rclpy.parameter.Parameter("forecast_csv", value=get_path(cfg, profile_path, "forecast_csv")),
                    rclpy.parameter.Parameter("route_profile_csv", value=get_path(cfg, profile_path, "route_profile_csv")),
                    rclpy.parameter.Parameter("drive_schedule_yaml", value=get_path(cfg, profile_path, "drive_schedule_yaml")),
                    rclpy.parameter.Parameter("drive_eff_map", value=get_path(cfg, profile_path, "drive_eff_map")),
                    rclpy.parameter.Parameter("regen_eff_map", value=get_path(cfg, profile_path, "regen_eff_map")),
                    rclpy.parameter.Parameter("rint_map", value=get_path(cfg, profile_path, "rint_map")),
                    rclpy.parameter.Parameter("panel_eff_map", value=get_path(cfg, profile_path, "panel_eff_map")),
                    rclpy.parameter.Parameter("mppt_eff_map", value=get_path(cfg, profile_path, "mppt_eff_map")),
                    rclpy.parameter.Parameter("drive_map_eco", value=get_path(cfg, profile_path, "drive_map_eco")),
                    rclpy.parameter.Parameter("drive_map_power", value=get_path(cfg, profile_path, "drive_map_power")),
                    rclpy.parameter.Parameter("regen_map_eco", value=get_path(cfg, profile_path, "regen_map_eco")),
                    rclpy.parameter.Parameter("regen_map_power", value=get_path(cfg, profile_path, "regen_map_power")),
                    rclpy.parameter.Parameter("ocv_soc_map", value=get_path(cfg, profile_path, "ocv_soc_map")),
                    rclpy.parameter.Parameter("params_yaml", value=str(profile_path)),
                    rclpy.parameter.Parameter("forecast_time_mode", value=str(sim_cfg.get("forecast_time_mode", runtime_cfg.get("forecast_time_mode", "auto")))),
                    rclpy.parameter.Parameter("forecast_time_tz", value=str(runtime_cfg.get("forecast_time_tz", "UTC"))),
                    rclpy.parameter.Parameter("forecast_start_time_utc", value=str(sim_cfg.get("forecast_start_time_utc", sim_cfg.get("start_utc", "")))),
                    rclpy.parameter.Parameter("publish_rate_hz", value=float(sim_cfg.get("gps_rate_hz", 2.0))),
                    rclpy.parameter.Parameter("init_speed_kmh", value=float(sim_cfg.get("v0_kmh", sim_cfg.get("gps_init_speed_kmh", 45.0)))),
                    rclpy.parameter.Parameter("soc0", value=float(sim_cfg.get("soc0", 0.95))),
                    rclpy.parameter.Parameter("Tb0", value=float(sim_cfg.get("Tb0", 30.0))),
                    rclpy.parameter.Parameter("s0_km", value=float(sim_cfg.get("start_s_km", 0.0))),
                ]
            )

        self.publish_rate_hz = max(0.2, float(self.get_parameter("publish_rate_hz").value))
        self.forecast_csv = resolve_path(str(self.get_parameter("forecast_csv").value), "inputs")
        route_profile_csv = str(self.get_parameter("route_profile_csv").value or "").strip()
        self.route_profile = pd.read_csv(resolve_path(route_profile_csv, "inputs")) if route_profile_csv else None
        drive_schedule_yaml = str(self.get_parameter("drive_schedule_yaml").value or "").strip()
        self.drive_schedule = DriveSchedule.from_yaml(resolve_path(drive_schedule_yaml, "inputs")) if drive_schedule_yaml else None

        self.df = pd.read_csv(self.forecast_csv)
        if "time" in self.df.columns:
            t = pd.to_datetime(self.df["time"], format="mixed", errors="coerce")
            tzname = str(self.get_parameter("forecast_time_tz").value or "UTC")
            if t.dt.tz is None:
                if tzname.upper() == "UTC":
                    t = t.dt.tz_localize("UTC")
                else:
                    t = t.dt.tz_localize(tzname, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
            else:
                t = t.dt.tz_convert("UTC")
            self.df["time"] = t

        self.start_time_utc = datetime.now(timezone.utc)
        raw_start = str(self.get_parameter("forecast_start_time_utc").value or "").strip()
        if raw_start:
            try:
                self.start_time_utc = datetime.fromisoformat(raw_start.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError as exc:
                self.get_logger().warning(
                    f"Invalid forecast_start_time_utc={raw_start!r}; using current UTC: {exc}"
                )

        self.model = SolarCarModel(
            resolve_path(str(self.get_parameter("drive_eff_map").value), "maps"),
            resolve_path(str(self.get_parameter("regen_eff_map").value), "maps"),
            resolve_path(str(self.get_parameter("rint_map").value), "maps"),
            params=Params(dt=1.0 / self.publish_rate_hz),
            panel_eff_map_path=resolve_path(str(self.get_parameter("panel_eff_map").value), "maps") if str(self.get_parameter("panel_eff_map").value) else None,
            mppt_eff_map_path=resolve_path(str(self.get_parameter("mppt_eff_map").value), "maps") if str(self.get_parameter("mppt_eff_map").value) else None,
            drive_map_eco_path=resolve_path(str(self.get_parameter("drive_map_eco").value), "maps") if str(self.get_parameter("drive_map_eco").value) else None,
            drive_map_power_path=resolve_path(str(self.get_parameter("drive_map_power").value), "maps") if str(self.get_parameter("drive_map_power").value) else None,
            regen_map_eco_path=resolve_path(str(self.get_parameter("regen_map_eco").value), "maps") if str(self.get_parameter("regen_map_eco").value) else None,
            regen_map_power_path=resolve_path(str(self.get_parameter("regen_map_power").value), "maps") if str(self.get_parameter("regen_map_power").value) else None,
            ocv_soc_map_path=resolve_path(str(self.get_parameter("ocv_soc_map").value), "maps") if str(self.get_parameter("ocv_soc_map").value) else None,
        )
        params_yaml = str(self.get_parameter("params_yaml").value or "").strip()
        if params_yaml:
            _profile_path, cfg = load_profile(params_yaml)
            model_cfg = get_section(cfg, "model")
            for key, value in model_cfg.items():
                if hasattr(self.model.p, key):
                    try:
                        setattr(self.model.p, key, float(value))
                    except Exception:
                        setattr(self.model.p, key, value)
        self.v_cmd_kmh = float(self.get_parameter("init_speed_kmh").value)
        self.v_exec_kmh = float(self.get_parameter("init_speed_kmh").value)
        self.s_km = float(self.get_parameter("s0_km").value)
        self.z = float(self.get_parameter("soc0").value)
        self.Tb = float(self.get_parameter("Tb0").value)
        self.last_step = None
        self.exec_time_sec = 0.0
        self.limiter = SmoothRateLimiter(
            min_value=0.0,
            max_value=140.0,
            tau_sec=float(self.get_parameter("filter_tau_sec").value),
            rise_rate=float(self.get_parameter("accel_limit_kmhps").value),
            fall_rate=float(self.get_parameter("decel_limit_kmhps").value),
            initial_value=self.v_exec_kmh,
        )
        self.limiter.reset(self.v_exec_kmh, now=0.0)

        self.pub_speed = self.create_publisher(Float32, "/vehicle/speed_kmh", 10)
        self.pub_s = self.create_publisher(Float32, "/vehicle/s_km", 10)
        self.pub_soc = self.create_publisher(Float32, "/vehicle/batt_soc", 10)
        self.pub_tb = self.create_publisher(Float32, "/vehicle/batt_temp_c", 10)
        self.pub_i = self.create_publisher(Float32, "/vehicle/batt_current_a", 10)
        self.pub_v = self.create_publisher(Float32, "/vehicle/batt_voltage_v", 10)
        self.pub_solar = self.create_publisher(Float32, "/vehicle/solar_power_w", 10)
        self.pub_alt = self.create_publisher(Float32, "/vehicle/altitude_m", 10)
        self.create_subscription(Float32, "/planner/speed_cmd", self._on_speed_cmd, 10)
        self.timer = self.create_timer(1.0 / self.publish_rate_hz, self._step)
        self.get_logger().info("SolarStateNode started.")

    def _on_speed_cmd(self, msg: Float32) -> None:
        self.v_cmd_kmh = float(msg.data)

    def _forecast_row(self, now_utc: datetime):
        if "time" in self.df.columns and self.df["time"].notna().any():
            idx = int(np.searchsorted(self.df["time"].values, np.datetime64(now_utc)) - 1)
            idx = int(np.clip(idx, 0, len(self.df) - 1))
            return self.df.iloc[idx]
        idx = int(np.clip(int(self.exec_time_sec / max(1.0, 3600.0 / self.publish_rate_hz)), 0, len(self.df) - 1))
        return self.df.iloc[idx]

    def _route_value(self, field: str, default: float) -> float:
        if self.route_profile is None:
            return float(default)
        try:
            return float(interpolate_profile(self.route_profile, self.s_km, field, default))
        except Exception:
            return float(default)

    def _step(self) -> None:
        now_sec = self.get_clock().now().nanoseconds / 1e9
        if self.last_step is None:
            self.last_step = now_sec
        dt = max(1.0 / self.publish_rate_hz, now_sec - self.last_step)
        self.last_step = now_sec
        self.exec_time_sec += dt
        self.v_exec_kmh = float(self.limiter.update(self.v_cmd_kmh, now=self.exec_time_sec))
        self.s_km += self.v_exec_kmh * (dt / 3600.0)

        now_utc = self.start_time_utc + timedelta(seconds=self.exec_time_sec)
        row = self._forecast_row(now_utc)
        ghi = float(row.get("GHI", 0.0))
        tcell = float(row.get("Tcell_C", 40.0))
        tamb = float(row.get("Tamb_C", 30.0))
        headwind = float(row.get("headwind_ms", self._route_value("headwind_ms", 0.0)))
        slope_pct = self._route_value("slope_pct", float(row.get("slope_pct", 0.0)))
        alt_m = self._route_value("alt_m", self._route_value("altitude_m", 0.0))

        drive_now = self.drive_schedule.is_drive_time(now_utc) if self.drive_schedule is not None else True
        aux_power_w = self.model.scheduled_auxiliary_power(
            is_driving=drive_now,
            irradiance_wm2=ghi,
        )
        out = self.model.electrical_balance(
            self.v_exec_kmh / 3.6,
            slope_pct,
            self.z,
            self.Tb,
            ghi,
            tcell,
            headwind_ms=headwind,
            aux_power_w=aux_power_w,
        )
        p_pack = float(out["P_pack"])
        current_a = float(out["I"])
        voltage_v = float(out["V"])
        solar_w = float(out["P_pv"])
        self.z = float(
            np.clip(
                self.model.soc_step(
                    self.z,
                    p_pack,
                    dt,
                    current_a=current_a,
                    Tbat_C=self.Tb,
                ),
                self.model.p.soc_min,
                self.model.p.soc_max,
            )
        )
        heat_gain = 0.015 * abs(current_a) + 0.002 * max(0.0, p_pack / 100.0)
        self.Tb += dt * (heat_gain + 0.003 * (tamb - self.Tb))

        self.pub_speed.publish(Float32(data=float(self.v_exec_kmh)))
        self.pub_s.publish(Float32(data=float(self.s_km)))
        self.pub_soc.publish(Float32(data=float(self.z)))
        self.pub_tb.publish(Float32(data=float(self.Tb)))
        self.pub_i.publish(Float32(data=float(current_a)))
        self.pub_v.publish(Float32(data=float(voltage_v)))
        self.pub_solar.publish(Float32(data=float(solar_w)))
        self.pub_alt.publish(Float32(data=float(alt_m)))


def main() -> None:
    rclpy.init()
    node = SolarStateNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
