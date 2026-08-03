import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.fit_battery_ecm_from_pulses import (
    BatteryEvidenceError,
    FitLimits,
    fit_positive_surface,
    identify,
    load_pulse_data,
)


def _write_synthetic_evidence(tmp_path: Path) -> tuple[Path, Path]:
    rest_rows = []
    for index, soc in enumerate(np.linspace(0.05, 0.95, 18)):
        rest_rows.append(
            {
                "rest_id": f"rest-{index}",
                "split": "validation" if index in {3, 9, 15} else "train",
                "soc_reference": soc,
                "temp_c": [-5.0, 15.0, 35.0][index % 3],
                "rest_duration_sec": 2400.0,
                "rest_voltage_v": 80.0 + 28.0 * soc,
                "rest_current_a": 0.0,
                "rest_voltage_slope_uv_per_s": 0.0,
                "soc_reference_method": "coulomb_counted_from_full",
                "current_accuracy_a": 0.02,
                "voltage_accuracy_v": 0.02,
                "source_file": "synthetic_rest_source.csv",
            }
        )
    pulse_rows = []
    for index, soc in enumerate(np.linspace(0.05, 0.95, 20)):
        temp = [-10.0, 5.0, 20.0, 35.0][index % 4]
        split = "validation" if index in {0, 6, 13, 18} else "train"
        current = [10.0, 20.0, 30.0][index % 3]
        ocv = 80.0 + 28.0 * soc
        r0 = 0.12 - 0.010 * soc + 0.0004 * (25.0 - temp)
        r1 = 0.025 + 0.003 * (soc - 0.5) ** 2
        tau = 25.0 + 0.2 * (25.0 - temp)
        common = {
            "test_id": f"pulse-{index}",
            "split": split,
            "step_start_time_s": 10.0,
            "temp_c": temp,
            "soc_reference": soc,
            "pre_rest_duration_sec": 2400.0,
            "pre_rest_voltage_slope_uv_per_s": 0.0,
            "soc_reference_method": "coulomb_counted_from_full",
            "current_accuracy_a": 0.02,
            "voltage_accuracy_v": 0.02,
            "source_file": "synthetic_pulse_source.csv",
        }
        for time_s in (0.0, 5.0, 9.9):
            pulse_rows.append({**common, "time_s": time_s, "phase": "pre_rest", "current_a": 0.0, "voltage_v": ocv})
        for time_s in np.arange(10.05, 30.0, 0.2):
            elapsed = time_s - 10.0
            voltage = ocv - current * r0 - current * r1 * (1.0 - np.exp(-elapsed / tau))
            pulse_rows.append({**common, "time_s": time_s, "phase": "pulse", "current_a": current, "voltage_v": voltage})
    rest_path = tmp_path / "battery_rest.csv"
    pulse_path = tmp_path / "battery_pulse.csv"
    pd.DataFrame(rest_rows).to_csv(rest_path, index=False)
    pd.DataFrame(pulse_rows).to_csv(pulse_path, index=False)
    return rest_path, pulse_path


def test_physical_ecm_fit_removes_fixed_resistance_prior_and_writes_report(tmp_path):
    rest_path, pulse_path = _write_synthetic_evidence(tmp_path)
    output = tmp_path / "out"
    summary = identify(rest_path, pulse_path, output, FitLimits())

    assert summary["gate_pass"] is True
    assert summary["fixed_cell_resistance_prior_used"] is False
    assert summary["loaded_voltage_slope_used_as_r0"] is False
    assert summary["checks"]["passivity"] is True
    assert summary["checks"]["operational_soc_boundary_coverage"] is True
    assert summary["checks"]["r0_low_soc_edge_holdout"] is True
    assert summary["checks"]["r0_high_soc_edge_holdout"] is True
    assert summary["checks"]["r0_direction_not_imposed_by_prior"] is True
    assert summary["surface_fits"]["r0"]["derivative_constraint_count"] == 0
    assert "never extrapolate" in summary["surface_fits"]["r0"]["outside_training_support_policy"]
    assert (output / "OCV_R0_1RC_complete_visual_report.html").is_file()
    assert (output / "R0_total_T_by_soc_identified.csv").is_file()
    persisted = json.loads((output / "battery_ecm_identification_summary.json").read_text(encoding="utf-8"))
    assert persisted["model_equations"]["current_sign"] == "positive discharge"


def test_pulse_format_requires_declared_step_start_time(tmp_path):
    frame = pd.DataFrame(
        {
            "test_id": ["p1"], "split": ["train"], "time_s": [0.0],
            "phase": ["pulse"], "current_a": [10.0], "voltage_v": [90.0],
            "temp_c": [25.0], "soc_reference": [0.5], "pre_rest_duration_sec": [2000.0],
            "soc_reference_method": ["coulomb_counted_from_full"], "source_file": ["raw.csv"],
        }
    )
    path = tmp_path / "pulse.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(BatteryEvidenceError, match="step_start_time_s"):
        load_pulse_data(path)


def test_promotion_fails_without_independent_high_soc_edge_holdout(tmp_path):
    rest_path, pulse_path = _write_synthetic_evidence(tmp_path)
    pulse = pd.read_csv(pulse_path)
    pulse.loc[pulse["test_id"] == "pulse-18", "split"] = "train"
    pulse.loc[pulse["test_id"] == "pulse-10", "split"] = "validation"
    pulse.to_csv(pulse_path, index=False)

    summary = identify(rest_path, pulse_path, tmp_path / "out_no_high_edge", FitLimits())

    assert summary["checks"]["minimum_validation_pulses"] is True
    assert summary["checks"]["r0_high_soc_edge_holdout"] is False
    assert summary["gate_pass"] is False


def test_r0_surface_preserves_an_evidence_supported_high_soc_upturn_by_default():
    rows = []
    for temp_c in (0.0, 20.0, 40.0):
        for soc in np.linspace(0.10, 0.95, 8):
            # Deliberately provide the unsupported shape that caused the legacy spike.
            value = 0.10 + 0.08 * soc**2 + 0.0005 * (25.0 - temp_c)
            rows.append(
                {
                    "split": "train",
                    "soc_reference": soc,
                    "temp_c": temp_c,
                    "r0_total_ohm": value,
                    "r0_total_ohm_sigma": 0.002,
                }
            )
    points = pd.DataFrame(rows)
    soc_grid = np.linspace(0.05, 0.95, 21)
    temp_grid = np.asarray([0.0, 20.0, 40.0])

    surface, info = fit_positive_surface(
        points,
        "r0_total_ohm",
        soc_grid,
        temp_grid,
        FitLimits(),
    )

    high_soc_values = surface.loc[:, surface.columns >= 0.50].to_numpy(dtype=float)
    assert np.all(high_soc_values[:, -1] > high_soc_values[:, 0])
    assert info["derivative_constraint_count"] == 0
    assert info["maximum_derivative_constraint_violation"] <= 1.0e-8
