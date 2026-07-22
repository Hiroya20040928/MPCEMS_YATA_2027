import pandas as pd

from scripts.validate_historical_replay_input import validate


def test_historical_replay_reports_missing_throttle_without_faking_it(tmp_path):
    path = tmp_path / "replay.csv"
    pd.DataFrame([
        {
            "time_utc": "2025-08-23T22:51:20Z",
            "s_km": 0.0,
            "speed_kmh": 0.0,
            "lat": -12.0,
            "lon": 130.0,
            "battery_current_a_obs": 1.0,
            "battery_voltage_v_obs": 100.0,
            "soc_pred": 0.98,
        },
        {
            "time_utc": "2025-08-23T22:51:25Z",
            "s_km": 0.01,
            "speed_kmh": 7.2,
            "lat": -12.0001,
            "lon": 130.0001,
            "battery_current_a_obs": 2.0,
            "battery_voltage_v_obs": 99.9,
            "soc_pred": 0.979,
        },
    ]).to_csv(path, index=False)
    result = validate(path)
    assert result["gate_pass"]
    assert result["checks"]["trajectory_replay_supported"]
    assert not result["checks"]["exact_throttle_replay_supported"]
    assert not result["checks"]["measured_soc_available"]
    assert result["checks"]["retrospective_soc_available"]
