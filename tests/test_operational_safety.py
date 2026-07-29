from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from mpc_solarcar.command_safety import decide_command
from mpc_solarcar.race_supervisor_logic import RaceSupervisor
from mpc_solarcar.route_progress import ProgressFusion, project_to_route
from scripts.rpi_usb_gateway import validate_telemetry
from scripts.validate_operational_inputs import validate


def test_command_is_zero_without_fresh_supervisor_permit():
    decision = decide_command(
        now_sec=10.0,
        start_sec=0.0,
        startup_hold_sec=2.0,
        permit=False,
        permit_age_sec=None,
        permit_timeout_sec=1.0,
        input_age_sec=0.1,
        input_timeout_sec=3.0,
        requested_kmh=80.0,
        requested_mode="eco",
    )
    assert not decision.valid
    assert decision.target_kmh == 0.0
    assert decision.mode == "stop"


def test_supervisor_requires_arm_preflight_gps_and_sustained_motion():
    supervisor = RaceSupervisor(start_speed_kmh=3.0, start_hold_sec=2.0, start_radius_m=100.0)
    assert supervisor.update(now_sec=0, preflight_running=True, speed_kmh=10, start_distance_m=0).state == "PREFLIGHT"
    supervisor.arm()
    assert supervisor.update(now_sec=1, preflight_running=True, speed_kmh=10, start_distance_m=20).state == "ARMED"
    result = supervisor.update(now_sec=3.1, preflight_running=True, speed_kmh=10, start_distance_m=20)
    assert result.state == "RACING"
    assert result.command_permit and result.progress_enabled
    degraded = supervisor.update(
        now_sec=4,
        preflight_running=True,
        speed_kmh=10,
        start_distance_m=20,
        telemetry_fresh=False,
    )
    assert degraded.state == "DEGRADED"
    assert not degraded.command_permit


def test_route_projection_and_progress_reject_large_jump():
    route = np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 1.1119]])
    progress, cross_track = project_to_route(0.0, 0.005, route)
    assert 0.5 < progress < 0.62
    assert cross_track < 1.0
    fusion = ProgressFusion(progress_km=0.1, max_jump_km=0.2)
    assert fusion.gps_update(progress, cross_track, enabled=True) == 0.1
    assert fusion.wheel_step(36.0, 1.0, enabled=False) == 0.1
    assert fusion.wheel_step(36.0, 1.0, enabled=True) > 0.1


def test_gateway_rejects_incomplete_telemetry():
    valid, reason = validate_telemetry({"type": "solar_state"}, 2)
    assert not valid
    assert "missing" in reason


def test_operational_validator_reports_bad_header_and_empty_schedule(tmp_path: Path):
    package = tmp_path / "project"
    (package / "data/route").mkdir(parents=True)
    (package / "data/weather").mkdir(parents=True)
    (package / "data/race").mkdir(parents=True)
    (package / "maps").mkdir(parents=True)
    (package / "data/route/route_waypoints.csv").write_text("wrong,columns\n1,2\n", encoding="utf-8")
    for name, text in {
        "route_profile.csv": "dist_km,slope_pct\n0,0\n1,0\n",
        "speed_profile.csv": "dist_km,v_max_kmh\n0,80\n1,80\n",
    }.items():
        (package / "data/route" / name).write_text(text, encoding="utf-8")
    (package / "data/weather/forecast.csv").write_text(
        "time,GHI,Tamb_C,Tcell_C,headwind_ms\n2027-01-01T00:00:00Z,1,20,20,0\n2027-01-01T00:10:00Z,1,20,20,0\n",
        encoding="utf-8",
    )
    (package / "data/race/stops.yaml").write_text("stops: []\n", encoding="utf-8")
    (package / "data/race/schedule.yaml").write_text("deny_by_default: true\ndrive_windows: []\n", encoding="utf-8")
    for name in ("drive.csv", "regen.csv", "rint.csv", "panel.csv", "mppt.csv", "ocv.csv"):
        (package / "maps" / name).write_text(",0,1\n0,0.9,0.9\n1,0.9,0.9\n", encoding="utf-8")
    profile = {
        "paths": {
            "route_waypoints_csv": "data/route/route_waypoints.csv",
            "route_profile_csv": "data/route/route_profile.csv",
            "speed_profile_csv": "data/route/speed_profile.csv",
            "forecast_csv": "data/weather/forecast.csv",
            "stop_yaml": "data/race/stops.yaml",
            "drive_schedule_yaml": "data/race/schedule.yaml",
            "drive_eff_map": "maps/drive.csv",
            "regen_eff_map": "maps/regen.csv",
            "rint_map": "maps/rint.csv",
            "panel_eff_map": "maps/panel.csv",
            "mppt_eff_map": "maps/mppt.csv",
            "ocv_soc_map": "maps/ocv.csv",
        },
        "model": {"m": 100, "CdA": 0.2, "Crr": 0.01, "E_nom_Wh": 5000},
    }
    profile_path = package / "profile.yaml"
    profile_path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    report = validate(profile_path, "race", Path(__file__).parents[1] / "config/operational_data_contracts.yaml")
    assert not report["gate_pass"]
    messages = json.dumps(report["errors"])
    assert "missing columns" in messages
    assert "drive window" in messages
