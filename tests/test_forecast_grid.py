import pandas as pd
import pytest

from mpc_solarcar.forecast_grid import build_time_distance_grid, slice_time_distance_grid


def test_forecast_grid_reduces_distance_rows_to_one_row_per_time():
    frame = pd.DataFrame([
        {"time": pd.Timestamp("2025-08-23T22:00:00Z"), "s_km": 0.0, "GHI": 0.0},
        {"time": pd.Timestamp("2025-08-23T22:00:00Z"), "s_km": 10.0, "GHI": 100.0},
        {"time": pd.Timestamp("2025-08-23T23:00:00Z"), "s_km": 0.0, "GHI": 200.0},
        {"time": pd.Timestamp("2025-08-23T23:00:00Z"), "s_km": 10.0, "GHI": 300.0},
    ])
    grid = build_time_distance_grid(frame)
    assert grid is not None
    sliced = slice_time_distance_grid(grid, 5.0)
    assert len(sliced) == 2
    assert sliced["GHI"].tolist() == pytest.approx([50.0, 250.0])
    assert sliced["s_km"].tolist() == pytest.approx([5.0, 5.0])
