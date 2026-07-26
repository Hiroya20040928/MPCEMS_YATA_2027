from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

import scripts.create_vehicle_project as project_creator
from scripts.check_vehicle_project_readiness import build_report, write_report
from scripts.validate_operational_inputs import validate_known_input


REPO_ROOT = Path(__file__).resolve().parents[1]


def _isolated_product_root(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "product"
    (root / "config").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "config" / "operational_data_contracts.yaml",
        root / "config" / "operational_data_contracts.yaml",
    )
    packages = root / "project_packages"
    packages.mkdir()
    shutil.copytree(
        REPO_ROOT / "project_packages" / "bwsc2027_template",
        packages / "bwsc2027_template",
    )
    monkeypatch.setattr(project_creator, "ROOT", root)
    return root


def _create(root: Path, name: str = "test_car") -> dict:
    return project_creator.create_project(
        project_name=name,
        vehicle_id="YATA-TEST-01",
        template_name="bwsc2027_template",
        output_root=root / "project_packages",
        event_name="BWSC test",
        timezone_name="Australia/Darwin",
        start_utc="2027-08-24T22:30:00Z",
        race_km=3035.5,
    )


def test_project_creation_is_non_destructive_and_generates_readiness(tmp_path, monkeypatch):
    root = _isolated_product_root(tmp_path, monkeypatch)
    result = _create(root)
    project = root / "project_packages" / "test_car"
    profile = yaml.safe_load((project / "profile.yaml").read_text(encoding="utf-8"))
    known = yaml.safe_load(
        (project / "data" / "known" / "vehicle_parameters.yaml").read_text(encoding="utf-8")
    )

    assert profile["meta"]["vehicle_id"] == "YATA-TEST-01"
    assert profile["runtime"]["forecast_time_tz"] == "Australia/Darwin"
    assert profile["simulation"]["start_utc"] == "2027-08-24T22:30:00Z"
    assert profile["mpc"]["race_km"] == 3035.5
    assert known["vehicle_id"] == "YATA-TEST-01"
    assert result["initial_readiness_gate_pass"] is False
    assert Path(result["readiness_outputs"]["latest_json"]).is_file()
    assert Path(result["readiness_outputs"]["latest_markdown"]).is_file()
    sils_report = build_report(
        project / "profile.yaml",
        "sils",
        root / "config" / "operational_data_contracts.yaml",
    )
    assert not sils_report["gate_pass"]
    assert "at least 2 telemetry rows" in sils_report["stages"]["sils"]["errors"][0]

    sentinel = project / "user_notes.txt"
    sentinel.write_text("preserve me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _create(root)
    assert sentinel.read_text(encoding="utf-8") == "preserve me"


@pytest.mark.parametrize("name", ("../escape", "a", "space name", "name/child"))
def test_project_creation_rejects_unsafe_names(tmp_path, monkeypatch, name):
    root = _isolated_product_root(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        _create(root, name)


def test_known_parameters_allow_explicit_unknown_but_reject_placeholders(tmp_path):
    path = tmp_path / "vehicle_parameters.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "vehicle_id": "CAR-01",
                "parameters": {
                    "mass_kg": {
                        "value": None,
                        "uncertainty": None,
                        "source_id": "unknown:not_yet_measured",
                    }
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    errors = []
    validate_known_input(path, errors)
    assert errors == []

    path.write_text(path.read_text(encoding="utf-8") + "note: REPLACE_ME\n", encoding="utf-8")
    errors = []
    validate_known_input(path, errors)
    assert any("unresolved placeholders" in item["message"] for item in errors)


def test_readiness_writer_produces_versioned_and_latest_reports(tmp_path):
    missing_profile = tmp_path / "missing_profile.yaml"
    report = build_report(
        missing_profile,
        "all",
        REPO_ROOT / "config" / "operational_data_contracts.yaml",
    )
    outputs = write_report(report, tmp_path / "readiness")
    assert not report["gate_pass"]
    assert report["blocker_count"] == 5
    assert Path(outputs["versioned_json"]).is_file()
    assert Path(outputs["latest_markdown"]).read_text(encoding="utf-8").startswith(
        "# 車両プロジェクト Readiness Report"
    )
