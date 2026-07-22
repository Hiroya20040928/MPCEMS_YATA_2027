from __future__ import annotations

import copy
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mpc_solarcar.live_launch import (
    atomic_copy_file,
    build_live_nodes,
    cfg_path,
    live_forecast_paths,
)
from mpc_solarcar.solar_profile import get_section, load_profile


def _setup(context):
    profile_yaml = LaunchConfiguration("profile_yaml").perform(context)
    profile_path, loaded_cfg = load_profile(profile_yaml)
    cfg = copy.deepcopy(loaded_cfg)
    live_cfg = cfg.setdefault("live", {})
    live_cfg["virtual_time_topic"] = "/replay/time_utc"
    # Historical SILS must never overwrite archived weather with today's
    # forecast and must never transmit to a real car or chase host.
    live_cfg.setdefault("weather", {})["enabled"] = False
    replay_cfg = get_section(live_cfg, "sils_replay")
    wifi_cfg = dict(get_section(live_cfg, "wifi_bridge"))
    wind_cfg = get_section(live_cfg, "wind_model")

    base_csv, raw_forecast_csv, corrected_csv = live_forecast_paths(profile_path, cfg)
    for destination in (raw_forecast_csv, corrected_csv):
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_copy_file(base_csv, target)
    nodes = build_live_nodes(profile_path, cfg, use_wifi=True)
    nodes.append(
        Node(
            package="mpc_solarcar",
            executable="telemetry_text_bridge_node",
            name="telemetry_text_bridge_node",
            parameters=[
                {
                    **{key: value for key, value in wifi_cfg.items() if key != "enabled"},
                    "enable_inbound": True,
                    "enable_outbound": True,
                    "solar_remote_host": "127.0.0.1",
                    "chase_remote_host": "127.0.0.1",
                    "send_to_solar": True,
                    "send_to_chase": False,
                    "prefer_direct_distance": True,
                    "allowed_solar_hosts": ["127.0.0.1"],
                }
            ],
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
                        "virtual_time_topic": "/replay/time_utc",
                        **{
                            key: value
                            for key, value in wind_cfg.items()
                            if key not in {"enabled", "corrected_forecast_csv"}
                        },
                    }
                ],
            )
        )
    replay_csv = cfg_path(profile_path, str(replay_cfg.get("csv_path", "")))
    nodes.append(
        Node(
            package="mpc_solarcar",
            executable="historical_telemetry_replay_node",
            name="historical_telemetry_replay_node",
            parameters=[
                {
                    "csv_path": replay_csv,
                    "target_host": "127.0.0.1",
                    "target_port": int(wifi_cfg.get("bind_port", 52001)),
                    "replay_rate": float(replay_cfg.get("replay_rate", 1.0)),
                    "start_row": int(replay_cfg.get("start_row", 0)),
                    "stop_after_rows": int(replay_cfg.get("stop_after_rows", 0)),
                    "auto_start": False,
                    "max_packets_per_tick": int(replay_cfg.get("max_packets_per_tick", 200)),
                    "replay_source": str(
                        replay_cfg.get("replay_source", "historical_measured_trajectory")
                    ),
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
