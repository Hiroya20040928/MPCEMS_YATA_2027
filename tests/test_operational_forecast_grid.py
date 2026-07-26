from pathlib import Path

import pandas as pd

from scripts.validate_operational_inputs import validate_csv


RULE = {
    "min_rows": 2,
    "max_median_interval_sec": 600,
    "allow_spatiotemporal_grid": True,
    "distance_columns": ["s_km", "route_progress_km"],
    "required_columns": {
        "time": {"type": "datetime_utc"},
        "GHI": {"type": "float", "min": 0},
    },
}


def _write(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_spatiotemporal_forecast_accepts_repeated_time_at_distinct_distance(tmp_path):
    path = tmp_path / "grid.csv"
    _write(path, [
        {"time": "2025-08-23T22:50:00Z", "s_km": 0.0, "GHI": 0.0},
        {"time": "2025-08-23T22:50:00Z", "s_km": 10.0, "GHI": 0.0},
        {"time": "2025-08-23T23:00:00Z", "s_km": 0.0, "GHI": 5.0},
        {"time": "2025-08-23T23:00:00Z", "s_km": 10.0, "GHI": 7.0},
    ])
    errors = []
    validate_csv("forecast", path, RULE, errors)
    assert errors == []


def test_spatiotemporal_forecast_rejects_duplicate_coordinate(tmp_path):
    path = tmp_path / "grid.csv"
    row = {"time": "2025-08-23T22:50:00Z", "s_km": 0.0, "GHI": 0.0}
    _write(path, [row, row])
    errors = []
    validate_csv("forecast", path, RULE, errors)
    assert any("grid coordinates must be unique" in item["message"] for item in errors)


def test_spatiotemporal_forecast_rejects_incomplete_rectangular_grid(tmp_path):
    path = tmp_path / "grid.csv"
    _write(path, [
        {"time": "2025-08-23T22:50:00Z", "s_km": 0.0, "GHI": 0.0},
        {"time": "2025-08-23T22:50:00Z", "s_km": 10.0, "GHI": 0.0},
        {"time": "2025-08-23T23:00:00Z", "s_km": 0.0, "GHI": 5.0},
    ])
    errors = []
    validate_csv("forecast", path, RULE, errors)
    assert any("incomplete rectangular time-distance grid" in item["message"] for item in errors)


def test_time_only_forecast_remains_valid_when_grid_support_is_enabled(tmp_path):
    path = tmp_path / "forecast.csv"
    _write(path, [
        {"time": "2025-08-23T22:50:00Z", "GHI": 0.0},
        {"time": "2025-08-23T23:00:00Z", "GHI": 5.0},
    ])
    errors = []
    validate_csv("forecast", path, RULE, errors)
    assert errors == []
