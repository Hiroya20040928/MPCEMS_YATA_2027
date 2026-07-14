from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mpc_solarcar.solar_profile import get_path, get_section, load_profile, resolve_relative_path


def _cfg_path(profile_path, raw: str) -> str:
    return resolve_relative_path(profile_path.parent, raw) if str(raw or "").strip() else ""


def _setup(context):
    profile_yaml = LaunchConfiguration("profile_yaml").perform(context)
    profile_path, cfg = load_profile(profile_yaml)
    runtime_cfg = get_section(cfg, "runtime")
    sim_cfg = get_section(cfg, "simulation")

    forecast_csv = get_path(cfg, profile_path, "forecast_csv")
    route_waypoints_csv = get_path(cfg, profile_path, "route_waypoints_csv")
    route_profile_csv = get_path(cfg, profile_path, "route_profile_csv")
    speed_profile_csv = get_path(cfg, profile_path, "speed_profile_csv")
    stop_yaml = get_path(cfg, profile_path, "stop_yaml")
    drive_schedule_yaml = get_path(cfg, profile_path, "drive_schedule_yaml")

    common_mpc = {
        "forecast_csv": forecast_csv,
        "route_profile_csv": route_profile_csv,
        "speed_profile_csv": speed_profile_csv,
        "stop_yaml": stop_yaml,
        "drive_schedule_yaml": drive_schedule_yaml,
        "drive_eff_map": get_path(cfg, profile_path, "drive_eff_map"),
        "regen_eff_map": get_path(cfg, profile_path, "regen_eff_map"),
        "rint_map": get_path(cfg, profile_path, "rint_map"),
        "panel_eff_map": get_path(cfg, profile_path, "panel_eff_map"),
        "mppt_eff_map": get_path(cfg, profile_path, "mppt_eff_map"),
        "drive_map_eco": get_path(cfg, profile_path, "drive_map_eco"),
        "drive_map_power": get_path(cfg, profile_path, "drive_map_power"),
        "regen_map_eco": get_path(cfg, profile_path, "regen_map_eco"),
        "regen_map_power": get_path(cfg, profile_path, "regen_map_power"),
        "ocv_soc_map": get_path(cfg, profile_path, "ocv_soc_map"),
        "params_yaml": str(profile_path),
        "forecast_time_mode": str(sim_cfg.get("forecast_time_mode", runtime_cfg.get("forecast_time_mode", "auto"))),
        "forecast_time_tz": str(runtime_cfg.get("forecast_time_tz", "Australia/Darwin")),
        "forecast_start_time_utc": str(sim_cfg.get("forecast_start_time_utc", sim_cfg.get("start_utc", ""))),
        "soc0": float(sim_cfg.get("soc0", 0.95)),
        "Tb0": float(sim_cfg.get("Tb0", 30.0)),
        "s0_km": float(sim_cfg.get("start_s_km", 0.0)),
    }

    return [
        Node(
            package="mpc_solarcar",
            executable="gps_sim_node",
            name="gps_sim_node",
            parameters=[
                {
                    "route_csv": route_waypoints_csv,
                    "dt": float(sim_cfg.get("gps_rate_hz", 1.0)),
                    "init_speed_kmh": float(sim_cfg.get("gps_init_speed_kmh", sim_cfg.get("v0_kmh", 45.0))),
                }
            ],
        ),
        Node(
            package="mpc_solarcar",
            executable="solar_state_node",
            name="solar_state_node",
            parameters=[
                {
                    "profile_yaml": str(profile_path),
                    "forecast_csv": forecast_csv,
                    "route_profile_csv": route_profile_csv,
                    "params_yaml": str(profile_path),
                    "publish_rate_hz": float(sim_cfg.get("gps_rate_hz", 1.0)),
                    "init_speed_kmh": float(sim_cfg.get("v0_kmh", sim_cfg.get("gps_init_speed_kmh", 45.0))),
                    "soc0": float(sim_cfg.get("soc0", 0.95)),
                    "Tb0": float(sim_cfg.get("Tb0", 30.0)),
                    "s0_km": float(sim_cfg.get("start_s_km", 0.0)),
                    "forecast_time_mode": str(sim_cfg.get("forecast_time_mode", runtime_cfg.get("forecast_time_mode", "auto"))),
                    "forecast_time_tz": str(runtime_cfg.get("forecast_time_tz", "Australia/Darwin")),
                    "forecast_start_time_utc": str(sim_cfg.get("forecast_start_time_utc", sim_cfg.get("start_utc", ""))),
                    "drive_eff_map": common_mpc["drive_eff_map"],
                    "regen_eff_map": common_mpc["regen_eff_map"],
                    "rint_map": common_mpc["rint_map"],
                    "panel_eff_map": common_mpc["panel_eff_map"],
                    "mppt_eff_map": common_mpc["mppt_eff_map"],
                    "drive_map_eco": common_mpc["drive_map_eco"],
                    "drive_map_power": common_mpc["drive_map_power"],
                    "regen_map_eco": common_mpc["regen_map_eco"],
                    "regen_map_power": common_mpc["regen_map_power"],
                    "ocv_soc_map": common_mpc["ocv_soc_map"],
                }
            ],
        ),
        Node(
            package="mpc_solarcar",
            executable="mpc_node",
            name="mpc_node",
            parameters=[common_mpc],
        ),
        Node(
            package="mpc_solarcar",
            executable="dashboard_node",
            name="dashboard_node",
            parameters=[
                {
                    "host": str(runtime_cfg.get("dashboard_host", "0.0.0.0")),
                    "port": int(runtime_cfg.get("dashboard_port", 8080)),
                }
            ],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("profile_yaml", default_value="config/solar/bwsc_2027_demo.yaml"),
            OpaqueFunction(function=_setup),
        ]
    )
