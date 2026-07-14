import ast
from configparser import ConfigParser
from pathlib import Path
import re

import pytest
import yaml

from scripts.create_solarcar_only_package import (
    CURRENT_FITTED_PACKAGE,
    TOP_LEVEL_FILES,
    bundle_current_fitted_evidence,
)


ROOT = Path(__file__).resolve().parents[1]


def test_ament_python_installs_console_scripts_in_ros_libexec_directory():
    parser = ConfigParser()
    parser.read(ROOT / "setup.cfg", encoding="utf-8")

    expected = "$base/lib/mpc_solarcar"
    assert parser.get("develop", "script_dir") == expected
    assert parser.get("install", "install_scripts") == expected


def test_release_builder_keeps_ros_layout_and_windows_installer_files():
    assert "setup.cfg" in TOP_LEVEL_FILES
    assert "Install-SolarSim.ps1" in TOP_LEVEL_FILES


def test_release_builder_bundles_grounded_source_documents(tmp_path: Path):
    package = tmp_path / "project_packages" / CURRENT_FITTED_PACKAGE
    evidence = package / "data" / "identification" / "evidence"
    evidence.mkdir(parents=True)
    source = tmp_path / "motor_test.xlsx"
    source.write_bytes(b"measured-map-evidence")
    grounded = evidence / "grounded_map_sources.yaml"
    grounded.write_text(
        yaml.safe_dump({"drive_regen": {"source_xlsx": str(source)}}),
        encoding="utf-8",
    )

    copied = bundle_current_fitted_evidence(tmp_path)
    payload = yaml.safe_load(grounded.read_text(encoding="utf-8"))
    bundled = package / payload["drive_regen"]["source_xlsx"]
    assert bundled.read_bytes() == b"measured-map-evidence"
    assert copied == [bundled.relative_to(tmp_path).as_posix()]


def test_blank_project_identification_manifests_reference_existing_evidence_templates():
    for project_name in ("bwsc2027_template", "other_template"):
        package = ROOT / "project_packages" / project_name
        manifest = yaml.safe_load(
            (package / "data" / "identification" / "identification_manifest.yaml").read_text(
                encoding="utf-8"
            )
        )
        for key in ("actual_event_yaml", "counterfactual_event_yaml", "terminal_anchor_yaml"):
            assert (package / manifest["inputs"][key]).is_file()
        assert (package / manifest["grounded_sources"]["grounded_map_summary_yaml"]).is_file()
        assert (package / manifest["evidence"]["notes_markdown"]).is_file()


def test_mle15_no_trouble_simulation_inputs_are_separate_from_historical_replay():
    package = ROOT / "project_packages" / CURRENT_FITTED_PACKAGE
    if not package.is_dir():
        pytest.skip("BWSC2025 fitted replay is intentionally absent from the blank release")
    profile = yaml.safe_load(
        (package / "profile_mle15_dcir_uncertain_terminal.yaml").read_text(encoding="utf-8")
    )
    paths = profile["paths"]

    assert paths["stop_yaml"].endswith("bwsc2025_control_stops.yaml")
    assert paths["drive_schedule_yaml"].endswith("bwsc2025_drive_schedule.yaml")
    assert paths["actual_stop_yaml"].endswith("bwsc2025_actual_stops.yaml")
    assert paths["actual_drive_schedule_yaml"].endswith("bwsc2025_actual_drive_schedule.yaml")
    assert paths["forecast_csv"].endswith("bwsc2025_nominal_fullcourse_weather_grid.csv")

    stops = yaml.safe_load((package / paths["stop_yaml"]).read_text(encoding="utf-8"))["stops"]
    assert len(stops) == 9
    assert all(stop["kind"] == "control_stop" and stop["is_control_stop"] for stop in stops)

    schedule = yaml.safe_load((package / paths["drive_schedule_yaml"]).read_text(encoding="utf-8"))
    assert schedule["deny_by_default"] is True
    assert schedule["daily_windows"] == [
        {
            "start_local": "08:00",
            "end_local": "17:00",
            "tz": "Australia/Darwin",
            "v_min_kmh": 0.0,
            "v_max_kmh": 110.0,
        }
    ]

    weather_header = (package / paths["forecast_csv"]).open(encoding="utf-8").readline()
    assert "GHI" in weather_header and "Tamb_C" in weather_header
    assert "fault" not in weather_header.lower()

    sim_source = (ROOT / "scripts" / "solar_sim.py").read_text(encoding="utf-8")
    assert "actual_stop_yaml" not in sim_source
    assert "actual_drive_schedule_yaml" not in sim_source


def test_mpc_profile_loader_keeps_nested_cost_config_out_of_ros_parameters():
    source = (ROOT / "mpc_solarcar" / "mpc_node.py").read_text(encoding="utf-8")
    assert "self.params_cfg = cfg if isinstance(cfg, dict) else {}" in source
    assert "if isinstance(val, dict) or val is None or not self.has_parameter(key):" in source


def test_every_literal_ros_parameter_read_is_declared():
    source = (ROOT / "mpc_solarcar" / "mpc_node.py").read_text(encoding="utf-8")
    declared = set(re.findall(r"declare_parameter\(['\"]([^'\"]+)", source))
    accessed = set(re.findall(r"get_parameter\(['\"]([^'\"]+)", source))
    assert accessed - declared == set()


def test_mpc_has_no_unresolved_self_method_calls_or_attributes():
    tree = ast.parse((ROOT / "mpc_solarcar" / "mpc_node.py").read_text(encoding="utf-8"))
    methods = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    inherited_calls = {
        "create_publisher",
        "create_subscription",
        "create_timer",
        "declare_parameter",
        "destroy_node",
        "get_clock",
        "get_logger",
        "get_parameter",
        "has_parameter",
        "set_parameters",
    }
    self_calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    }
    assert self_calls - methods - inherited_calls == set()

    loaded = set()
    stored = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if not isinstance(node.value, ast.Name) or node.value.id != "self":
            continue
        if isinstance(node.ctx, ast.Store):
            stored.add(node.attr)
        else:
            loaded.add(node.attr)
    assert loaded - stored - methods - inherited_calls == set()
