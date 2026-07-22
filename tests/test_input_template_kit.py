from pathlib import Path

import yaml

from scripts.validate_historical_replay_input import validate


ROOT = Path(__file__).resolve().parents[1]


def test_input_template_manifest_is_complete_and_unique():
    manifest = yaml.safe_load(
        (ROOT / "templates" / "input_template_manifest.yaml").read_text(encoding="utf-8")
    )
    required = manifest["required_template_files"]
    assert len(required) == len(set(required))
    missing = [raw for raw in required if not (ROOT / raw).is_file()]
    assert missing == []


def test_historical_sils_template_declares_measured_soc_and_throttle():
    result = validate(
        ROOT / "templates" / "historical_sils_replay_template.csv",
        strict_throttle=True,
    )
    assert result["gate_pass"]
    assert result["checks"]["measured_soc_available"]
    assert result["checks"]["exact_throttle_replay_supported"]


def test_blank_projects_include_every_top_level_input_family():
    for project_name in ("bwsc2027_template", "other_template"):
        project = ROOT / "project_packages" / project_name
        expected = (
            "data/known/vehicle_parameters.yaml",
            "data/known/component_catalog.csv",
            "data/known/sensor_catalog.csv",
            "data/known/engineering_map_priors.yaml",
            "data/identification/identification_manifest.yaml",
            "data/identification/raw/observed_replay_log.csv",
            "data/route/route_waypoints.csv",
            "data/route/route_profile.csv",
            "data/route/speed_profile.csv",
            "data/weather/forecast_10min.csv",
            "data/race/control_stops.yaml",
            "data/race/drive_schedule.yaml",
            "maps/drive_eff_map.csv",
            "maps/regen_eff_map.csv",
            "maps/rint_map.csv",
            "maps/panel_eff_map.csv",
            "maps/mppt_eff_map.csv",
            "maps/ocv_soc_curve.csv",
            "profile.yaml",
        )
        assert [raw for raw in expected if not (project / raw).is_file()] == []
        profile = yaml.safe_load((project / "profile.yaml").read_text(encoding="utf-8"))
        replay = profile["live"]["sils_replay"]
        assert replay["csv_path"] == "data/identification/raw/observed_replay_log.csv"
        assert replay["replay_source"] == "historical_measured_trajectory"
