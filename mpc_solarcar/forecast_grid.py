"""Rectangular time-distance forecast preparation for live MPC."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_time_distance_grid(frame: pd.DataFrame) -> dict | None:
    distance_column = next(
        (name for name in ("s_km", "route_progress_km") if name in frame.columns),
        "",
    )
    if not distance_column or "time" not in frame.columns or not frame["time"].duplicated().any():
        return None
    work = frame.copy()
    work[distance_column] = pd.to_numeric(work[distance_column], errors="coerce")
    work = work.dropna(subset=["time", distance_column])
    work = work.sort_values(["time", distance_column]).drop_duplicates(["time", distance_column], keep="last")
    times = pd.Index(work["time"].drop_duplicates().sort_values())
    distances = np.asarray(sorted(work[distance_column].unique()), dtype=float)
    if len(times) < 2 or len(distances) < 2:
        return None
    matrices = {}
    for column in work.columns:
        if column in {"time", distance_column}:
            continue
        numeric = pd.to_numeric(work[column], errors="coerce")
        if numeric.notna().sum() == 0:
            continue
        table = work.assign(_value=numeric).pivot(index="time", columns=distance_column, values="_value")
        table = table.reindex(index=times, columns=distances)
        table = table.interpolate(axis=0, limit_direction="both").interpolate(axis=1, limit_direction="both")
        table = table.ffill().bfill().ffill(axis=1).bfill(axis=1)
        matrices[column] = table.to_numpy(dtype=float)
    if not matrices:
        return None
    return {
        "distance_column": distance_column,
        "times": times,
        "distances": distances,
        "matrices": matrices,
    }


def slice_time_distance_grid(payload: dict, distance_km: float) -> pd.DataFrame:
    distances = payload["distances"]
    value = float(np.clip(float(distance_km), float(distances[0]), float(distances[-1])))
    upper = int(np.searchsorted(distances, value, side="left"))
    if upper <= 0:
        lower = upper = 0
        alpha = 0.0
    elif upper >= len(distances):
        lower = upper = len(distances) - 1
        alpha = 0.0
    else:
        lower = upper - 1
        width = max(float(distances[upper] - distances[lower]), 1.0e-12)
        alpha = (value - float(distances[lower])) / width
    output = pd.DataFrame({"time": payload["times"]})
    for column, matrix in payload["matrices"].items():
        output[column] = (1.0 - alpha) * matrix[:, lower] + alpha * matrix[:, upper]
    output[payload["distance_column"]] = value
    return output.reset_index(drop=True)
