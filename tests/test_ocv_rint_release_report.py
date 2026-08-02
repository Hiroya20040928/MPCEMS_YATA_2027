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
