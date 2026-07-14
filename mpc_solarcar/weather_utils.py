from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


HOURLY_VARS = [
    "temperature_2m",
    "shortwave_radiation",
    "wind_speed_10m",
    "wind_direction_10m",
]


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "solar-ws-weather-utils/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def fetch_openmeteo_forecast(
    latitude: float,
    longitude: float,
    *,
    timezone_name: str = "UTC",
    forecast_days: int = 3,
    step_minutes: int = 10,
    tcell_gain: float = 0.03,
) -> pd.DataFrame:
    params = urllib.parse.urlencode(
        {
            "latitude": float(latitude),
            "longitude": float(longitude),
            "forecast_days": int(max(1, forecast_days)),
            "hourly": ",".join(HOURLY_VARS),
            "timezone": str(timezone_name or "UTC"),
        }
    )
    payload = _fetch_json(f"https://api.open-meteo.com/v1/forecast?{params}")
    hourly = payload.get("hourly", {}) or {}
    df = pd.DataFrame(hourly)
    if df.empty or "time" not in df.columns:
        return pd.DataFrame(columns=["time", "GHI", "Tamb_C", "Tcell_C", "headwind_ms", "wind_speed_ms", "wind_dir_deg"])
    time_local = pd.to_datetime(df["time"], format="mixed", errors="coerce")
    work = pd.DataFrame(
        {
            "time_local": time_local,
            "Tamb_C": pd.to_numeric(df.get("temperature_2m"), errors="coerce"),
            "GHI": pd.to_numeric(df.get("shortwave_radiation"), errors="coerce"),
            "wind_speed_ms": pd.to_numeric(df.get("wind_speed_10m"), errors="coerce"),
            "wind_dir_deg": pd.to_numeric(df.get("wind_direction_10m"), errors="coerce"),
        }
    ).dropna(subset=["time_local"])
    if work.empty:
        return pd.DataFrame(columns=["time", "GHI", "Tamb_C", "Tcell_C", "headwind_ms", "wind_speed_ms", "wind_dir_deg"])
    work = work.set_index("time_local").sort_index()
    freq = f"{max(1, int(step_minutes))}min"
    work = work.resample(freq).interpolate(method="time").ffill().bfill()
    work["Tcell_C"] = work["Tamb_C"] + float(tcell_gain) * work["GHI"].fillna(0.0)
    work["headwind_ms"] = 0.0
    work = work.reset_index()
    work["time"] = work["time_local"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return work[["time", "GHI", "Tamb_C", "Tcell_C", "headwind_ms", "wind_speed_ms", "wind_dir_deg"]]


def write_forecast_csv(df: pd.DataFrame, out_csv: str | Path) -> None:
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    if "time" in work.columns:
        work = work.sort_values("time")
    work.to_csv(out_path, index=False)
