from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mpc_solarcar.live_launch import build_live_nodes, live_forecast_paths
from mpc_solarcar.solar_profile import get_section, load_profile


def _setup(context):
    profile_yaml = LaunchConfiguration("profile_yaml").perform(context)
    profile_path, cfg = load_profile(profile_yaml)
    live_cfg = get_section(cfg, "live")
    wifi_cfg = get_section(live_cfg, "wifi_bridge")
    wind_cfg = get_section(live_cfg, "wind_model")

    _base_csv, raw_forecast_csv, corrected_csv = live_forecast_paths(profile_path, cfg)

    nodes = build_live_nodes(profile_path, cfg, use_wifi=True)
    nodes.append(
        Node(
            package="mpc_solarcar",
            executable="telemetry_text_bridge_node",
            name="telemetry_text_bridge_node",
            parameters=[{key: value for key, value in wifi_cfg.items() if key != "enabled"}],
        )
    )
    if bool(wind_cfg.get("enabled", True)):
        nodes.append(
            Node(
                package="mpc_solarcar",
                executable="wind_correction_node",
                name="wind_correction_node",
                parameters=[
                    {
                        "forecast_csv": raw_forecast_csv,
                        "corrected_forecast_csv": corrected_csv,
                        "forecast_time_tz": str(live_cfg.get("forecast_time_tz", "Australia/Darwin")),
                        **{
                            key: value
                            for key, value in wind_cfg.items()
                            if key not in {"enabled", "corrected_forecast_csv"}
                        },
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
