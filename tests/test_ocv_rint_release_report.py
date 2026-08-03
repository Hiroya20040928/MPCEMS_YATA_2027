import json
from pathlib import Path

import pandas as pd
import pytest

from mpc_solarcar.solar_profile import ensure_live_release_allowed
from scripts.generate_ocv_rint_complete_visual_report import _voltage_residual_audit


def test_voltage_residual_audit_excludes_invalid_sensor_rows_from_zoom():
    replay = pd.DataFrame(
        {
            "soc_pred": [0.50, 0.90, 0.92, 0.36],
            "battery_current_a_obs": [5.0, 0.2, 8.0, 0.2],
            "battery_voltage_v_obs": [90.0, 101.0, 99.0, 0.0],
            "battery_voltage_v_pred": [90.5, 102.0, 100.0, 90.0],
            "exclude_voltage_fit": [False, False, False, True],
        }
    )

    clean, excluded, audit = _voltage_residual_audit(replay)

    assert len(clean) == 3
    assert len(excluded) == 1
    assert audit["excluded_rows"] == 1
    assert audit["clean_rows"] == 3
    assert audit["zoom_limits_v"][0] > -10.0
    assert audit["regions"]["very_high_soc_0p90_to_0p98"]["rows"] == 2


def test_explicit_research_profile_is_rejected_before_live_nodes_start():
    cfg = {
        "meta": {
            "release_status": "research_only_not_pulse_certified",
            "production_live_allowed": False,
        }
    }

    with pytest.raises(RuntimeError, match="Live startup blocked"):
        ensure_live_release_allowed(cfg, Path("research_profile.yaml"))


def test_legacy_profile_without_explicit_live_gate_is_not_silently_reclassified():
    ensure_live_release_allowed({"meta": {}}, Path("legacy_profile.yaml"))


def _production_profile(tmp_path: Path, summary: dict) -> tuple[dict, Path]:
    for filename in ("ocv.csv", "r0.csv", "r1.csv", "tau.csv"):
        (tmp_path / filename).write_text("x,y\n0,1\n", encoding="utf-8")
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    profile = tmp_path / "profile.yaml"
    cfg = {
        "meta": {"production_live_allowed": True, "release_status": "production"},
        "model": {"soc_min": 0.05, "soc_max": 0.98},
        "paths": {
            "ocv_soc_map": "ocv.csv",
            "rint_map": "r0.csv",
            "r1_map": "r1.csv",
            "tau_map": "tau.csv",
        },
        "identification": {
            "battery_ecm": {
                "summary_json": "summary.json",
                "ocv_csv": "ocv.csv",
                "r0_total_csv": "r0.csv",
                "r1_csv": "r1.csv",
                "tau_csv": "tau.csv",
            }
        },
    }
    return cfg, profile


def test_explicit_production_profile_requires_physical_battery_claims(tmp_path):
    cfg, profile = _production_profile(
        tmp_path,
        {
            "gate_pass": False,
            "fixed_cell_resistance_prior_used": True,
            "loaded_voltage_slope_used_as_r0": True,
            "operational_soc_range": [0.05, 0.98],
        },
    )

    with pytest.raises(RuntimeError, match="failed summary claims"):
        ensure_live_release_allowed(cfg, profile)


def test_explicit_production_profile_requires_full_runtime_soc_coverage(tmp_path):
    cfg, profile = _production_profile(
        tmp_path,
        {
            "gate_pass": True,
            "fixed_cell_resistance_prior_used": False,
            "loaded_voltage_slope_used_as_r0": False,
            "operational_soc_range": [0.05, 0.95],
        },
    )

    with pytest.raises(RuntimeError, match="does not cover runtime"):
        ensure_live_release_allowed(cfg, profile)


def test_explicit_production_profile_accepts_independent_full_range_ecm(tmp_path):
    cfg, profile = _production_profile(
        tmp_path,
        {
            "gate_pass": True,
            "fixed_cell_resistance_prior_used": False,
            "loaded_voltage_slope_used_as_r0": False,
            "operational_soc_range": [0.05, 0.98],
        },
    )

    ensure_live_release_allowed(cfg, profile)


def test_explicit_production_profile_rejects_runtime_map_substitution(tmp_path):
    cfg, profile = _production_profile(
        tmp_path,
        {
            "gate_pass": True,
            "fixed_cell_resistance_prior_used": False,
            "loaded_voltage_slope_used_as_r0": False,
            "operational_soc_range": [0.05, 0.98],
        },
    )
    (tmp_path / "runtime_r0.csv").write_text("x,y\n0,2\n", encoding="utf-8")
    cfg["paths"]["rint_map"] = "runtime_r0.csv"

    with pytest.raises(RuntimeError, match="runtime maps are not"):
        ensure_live_release_allowed(cfg, profile)
