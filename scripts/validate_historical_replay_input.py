#!/usr/bin/env python3
"""Fail-closed validation for a manually staged historical SILS telemetry CSV."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mpc_solarcar.solar_profile import get_section, load_profile, resolve_relative_path


def _first_column(columns: set[str], aliases: tuple[str, ...]) -> str:
    return next((name for name in aliases if name in columns), "")


def validate(path: Path, *, strict_throttle: bool = False) -> dict:
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "csv_path": str(path),
        "errors": [],
        "warnings": [],
        "checks": {},
    }
    if not path.is_file():
        result["errors"].append("replay CSV does not exist")
        result["gate_pass"] = False
        return result
    try:
        frame = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        result["errors"].append(f"replay CSV parse failed: {exc}")
        result["gate_pass"] = False
        return result
    columns = set(frame.columns)
    if len(frame) < 2:
        result["errors"].append(f"at least 2 telemetry rows are required; found {len(frame)}")
    time_col = "time_utc" if "time_utc" in columns else ("time" if "time" in columns else "")
    required = {"s_km", "speed_kmh", "lat", "lon"}
    missing = sorted(required - columns)
    if missing:
        result["errors"].append(f"missing trajectory columns: {', '.join(missing)}")
    if not time_col:
        result["errors"].append("missing time_utc/time column")
        timestamps = pd.Series(dtype="datetime64[ns, UTC]")
    else:
        timestamps = pd.to_datetime(frame[time_col], format="mixed", utc=True, errors="coerce")
        invalid = int(timestamps.isna().sum())
        if invalid:
            result["errors"].append(f"invalid UTC timestamps: {invalid}")
    invalid_timestamps = int(timestamps.isna().sum())
    valid_timestamps = timestamps.dropna()
    diffs = valid_timestamps.diff().dt.total_seconds().dropna()
    nonpositive = int((diffs <= 0.0).sum()) if len(diffs) else 0
    if nonpositive:
        result["errors"].append(f"timestamps are not strictly increasing: {nonpositive} rows")
    median_cadence = float(diffs[diffs > 0.0].median()) if (diffs > 0.0).any() else None
    max_gap = float(diffs.max()) if len(diffs) else None

    trajectory_numeric_errors = 0
    for column, lower, upper in (
        ("s_km", 0.0, None),
        ("speed_kmh", 0.0, None),
        ("lat", -90.0, 90.0),
        ("lon", -180.0, 180.0),
    ):
        if column not in columns:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        invalid_numeric = int((~numeric.map(math.isfinite)).sum())
        if invalid_numeric:
            trajectory_numeric_errors += invalid_numeric
            result["errors"].append(f"{column}: non-finite or non-numeric values: {invalid_numeric}")
            continue
        if lower is not None and (numeric < lower).any():
            trajectory_numeric_errors += 1
            result["errors"].append(f"{column}: value below {lower}")
        if upper is not None and (numeric > upper).any():
            trajectory_numeric_errors += 1
            result["errors"].append(f"{column}: value above {upper}")
        if column == "s_km" and (numeric.diff().dropna() < 0.0).any():
            trajectory_numeric_errors += 1
            result["errors"].append("s_km must be nondecreasing")

    current_col = _first_column(columns, ("battery_current_a_obs", "battery_current_a"))
    voltage_col = _first_column(columns, ("battery_voltage_v_obs", "battery_voltage_v"))
    measured_soc_col = _first_column(columns, ("soc_meas", "battery_soc_meas"))
    retrospective_soc_col = "soc_pred" if "soc_pred" in columns else ""
    throttle_col = _first_column(
        columns,
        ("throttle_pct", "throttle_cmd_pct", "throttle_opening_pct"),
    )
    battery_current = bool(current_col)
    battery_voltage = bool(voltage_col)
    soc_measured = bool(measured_soc_col)
    soc_retrospective = "soc_pred" in columns
    throttle_available = bool(throttle_col)
    throttle_valid = throttle_available
    if not battery_current or not battery_voltage:
        result["errors"].append("battery current and voltage observations are required")
    if not soc_measured and not soc_retrospective:
        result["errors"].append("soc_meas or documented retrospective soc_pred is required")
    for column in (current_col, voltage_col):
        if not column:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        invalid_numeric = int((~numeric.map(math.isfinite)).sum())
        if invalid_numeric:
            result["errors"].append(f"{column}: non-finite or non-numeric values: {invalid_numeric}")
    soc_col = measured_soc_col or retrospective_soc_col
    if soc_col:
        numeric_soc = pd.to_numeric(frame[soc_col], errors="coerce")
        invalid_soc = int((~numeric_soc.map(math.isfinite)).sum())
        if invalid_soc:
            result["errors"].append(f"{soc_col}: non-finite or non-numeric values: {invalid_soc}")
        elif ((numeric_soc < 0.0) | (numeric_soc > 1.0)).any():
            result["errors"].append(f"{soc_col}: values must remain within [0, 1]")
    if throttle_col:
        numeric_throttle = pd.to_numeric(frame[throttle_col], errors="coerce")
        invalid_throttle = int((~numeric_throttle.map(math.isfinite)).sum())
        if invalid_throttle:
            throttle_valid = False
            result["errors"].append(
                f"{throttle_col}: non-finite or non-numeric values: {invalid_throttle}"
            )
        elif ((numeric_throttle < 0.0) | (numeric_throttle > 100.0)).any():
            throttle_valid = False
            result["errors"].append(f"{throttle_col}: values must remain within [0, 100] percent")
    if not throttle_available:
        message = "actual throttle opening is absent; only measured-trajectory replay is supported"
        if strict_throttle:
            result["errors"].append(message)
        else:
            result["warnings"].append(message)
    if not soc_measured and soc_retrospective:
        result["warnings"].append("soc_pred is retrospective model output, not measured SoC")

    result["checks"] = {
        "row_count": int(len(frame)),
        "time_column": time_col,
        "first_utc": valid_timestamps.iloc[0].isoformat() if len(valid_timestamps) else "",
        "last_utc": valid_timestamps.iloc[-1].isoformat() if len(valid_timestamps) else "",
        "median_cadence_sec": median_cadence,
        "maximum_gap_sec": max_gap,
        "battery_current_available": battery_current,
        "battery_voltage_available": battery_voltage,
        "measured_soc_available": soc_measured,
        "retrospective_soc_available": soc_retrospective,
        "throttle_available": throttle_available,
        "trajectory_replay_supported": bool(
            len(frame) >= 2
            and not missing
            and time_col
            and invalid_timestamps == 0
            and nonpositive == 0
            and trajectory_numeric_errors == 0
        ),
        "exact_throttle_replay_supported": throttle_valid,
    }
    result["gate_pass"] = not result["errors"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv")
    source.add_argument("--profile")
    parser.add_argument("--output", required=True)
    parser.add_argument("--strict-throttle", action="store_true")
    args = parser.parse_args()
    if args.profile:
        profile_path, cfg = load_profile(args.profile)
        replay_cfg = get_section(get_section(cfg, "live"), "sils_replay")
        csv_path = Path(resolve_relative_path(profile_path.parent, str(replay_cfg.get("csv_path", ""))))
    else:
        csv_path = Path(args.csv).expanduser().resolve()
    result = validate(csv_path, strict_throttle=args.strict_throttle)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
