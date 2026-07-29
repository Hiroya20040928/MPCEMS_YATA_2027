import json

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


def test_historical_replay_rejects_header_only_input(tmp_path):
    path = tmp_path / "empty.csv"
    pd.DataFrame(
        columns=[
            "time_utc",
            "s_km",
            "speed_kmh",
            "lat",
            "lon",
            "battery_current_a",
            "battery_voltage_v",
            "soc_meas",
        ]
    ).to_csv(path, index=False)
    result = validate(path)
    assert not result["gate_pass"]
    assert not result["checks"]["trajectory_replay_supported"]
    assert any("at least 2 telemetry rows" in message for message in result["errors"])
    json.dumps(result, allow_nan=False)


def test_historical_replay_rejects_invalid_numeric_ranges(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame([
        {
            "time_utc": "2025-08-23T22:51:20Z",
            "s_km": 1.0,
            "speed_kmh": 0.0,
            "lat": -12.0,
            "lon": 130.0,
            "battery_current_a": 1.0,
            "battery_voltage_v": 100.0,
            "soc_meas": 0.9,
            "throttle_pct": 0.0,
        },
        {
            "time_utc": "2025-08-23T22:51:25Z",
            "s_km": 0.5,
            "speed_kmh": -1.0,
            "lat": 120.0,
            "lon": 130.0,
            "battery_current_a": "bad",
            "battery_voltage_v": 99.9,
            "soc_meas": 1.2,
            "throttle_pct": 120.0,
        },
    ]).to_csv(path, index=False)
    result = validate(path)
    assert not result["gate_pass"]
    assert not result["checks"]["trajectory_replay_supported"]
    assert any("s_km must be nondecreasing" in message for message in result["errors"])
    assert any("speed_kmh: value below" in message for message in result["errors"])
    assert any("lat: value above" in message for message in result["errors"])
    assert any("soc_meas: values must remain" in message for message in result["errors"])
    assert any("throttle_pct: values must remain" in message for message in result["errors"])
    assert not result["checks"]["exact_throttle_replay_supported"]
