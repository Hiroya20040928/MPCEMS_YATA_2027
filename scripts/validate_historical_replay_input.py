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


def _has_any(columns: set[str], aliases: tuple[str, ...]) -> bool:
    return any(name in columns for name in aliases)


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
    frame = pd.read_csv(path, low_memory=False)
    columns = set(frame.columns)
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
    valid_timestamps = timestamps.dropna()
    diffs = valid_timestamps.diff().dt.total_seconds().dropna()
    nonpositive = int((diffs <= 0.0).sum()) if len(diffs) else 0
    if nonpositive:
        result["errors"].append(f"timestamps are not strictly increasing: {nonpositive} rows")
    median_cadence = float(diffs[diffs > 0.0].median()) if (diffs > 0.0).any() else math.nan
    max_gap = float(diffs.max()) if len(diffs) else math.nan

    battery_current = _has_any(columns, ("battery_current_a_obs", "battery_current_a"))
    battery_voltage = _has_any(columns, ("battery_voltage_v_obs", "battery_voltage_v"))
    soc_measured = _has_any(columns, ("soc_meas", "battery_soc_meas"))
    soc_retrospective = "soc_pred" in columns
    throttle_available = _has_any(columns, ("throttle_pct", "throttle_cmd_pct", "throttle_opening_pct"))
    if not battery_current or not battery_voltage:
        result["errors"].append("battery current and voltage observations are required")
    if not soc_measured and not soc_retrospective:
        result["errors"].append("soc_meas or documented retrospective soc_pred is required")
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
        "trajectory_replay_supported": not missing and bool(time_col),
        "exact_throttle_replay_supported": throttle_available,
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
