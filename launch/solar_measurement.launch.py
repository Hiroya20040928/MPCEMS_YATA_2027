from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mpc_solarcar.solar_profile import get_section, load_profile, resolve_relative_path


def _cfg_path(profile_path, raw: str) -> str:
    return resolve_relative_path(profile_path.parent, raw) if str(raw or "").strip() else ""


def _setup(context):
    profile_yaml = LaunchConfiguration("profile_yaml").perform(context)
    profile_path, cfg = load_profile(profile_yaml)
    runtime_cfg = get_section(cfg, "runtime")
    logging_cfg = get_section(cfg, "logging")
    measurement_cfg = get_section(cfg, "measurement")
    distance_cfg = get_section(measurement_cfg, "distance")
    grade_cfg = get_section(measurement_cfg, "grade")
    meas_logging_cfg = get_section(measurement_cfg, "logging")

    nodes = [
        Node(
            package="mpc_solarcar",
            executable="solar_preflight_node",
            name="solar_preflight_node",
            parameters=[
                {
                    "require_speed": True,
                    "require_distance": bool(measurement_cfg.get("use_distance_node", True)),
                    "require_battery": False,
                    "require_planner": False,
                }
            ],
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
        Node(
            package="mpc_solarcar",
            executable="solar_logger_node",
            name="solar_logger_node",
            parameters=[
                {
                    "log_dir": _cfg_path(profile_path, str(logging_cfg.get("log_dir", "outputs/logs"))),
                    "file_prefix": str(meas_logging_cfg.get("file_prefix", "solar_measurement")),
                    "log_rate_hz": float(logging_cfg.get("log_rate_hz", 2.0)),
                }
            ],
        ),
    ]
    if bool(measurement_cfg.get("use_distance_node", True)):
        nodes.append(
            Node(
                package="mpc_solarcar",
                executable="distance_node",
                name="distance_node",
                parameters=[
                    {
                        "publish_rate_hz": float(distance_cfg.get("publish_rate_hz", 2.0)),
                        "max_dt_sec": float(distance_cfg.get("max_dt_sec", 2.5)),
                    }
                ],
            )
        )
    if bool(measurement_cfg.get("use_grade_node", True)):
        nodes.append(
            Node(
                package="mpc_solarcar",
                executable="grade_node",
                name="grade_node",
                parameters=[
                    {
                        "gps_topic": str(grade_cfg.get("gps_topic", "/vehicle/gps")),
                        "altitude_topic": str(grade_cfg.get("altitude_topic", "/vehicle/altitude_m")),
                        "min_speed_kmh": float(grade_cfg.get("min_speed_kmh", 5.0)),
                        "altitude_alpha": float(grade_cfg.get("altitude_alpha", 0.2)),
                        "min_delta_s_km": float(grade_cfg.get("min_delta_s_km", 0.01)),
                    }
                ],
            )
        )
    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("profile_yaml", default_value="config/solar/bwsc_2027_demo.yaml"),
            OpaqueFunction(function=_setup),
        ]
    )
