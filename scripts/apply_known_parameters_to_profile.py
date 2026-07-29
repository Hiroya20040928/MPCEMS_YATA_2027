#!/usr/bin/env python3
"""Create a new profile with only directly known vehicle constants applied."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import yaml


MAPPING = {
    "mass_kg": "m",
    "battery_nominal_energy_Wh": "E_nom_Wh",
    "battery_nominal_capacity_Ah": "Q_nom_Ah",
    "wheel_radius_m": "wheel_radius",
    "auxiliary_power_w": "P_aux",
    "pv_area_m2": "pv_area",
    "battery_min_voltage_v": "V_min",
    "battery_max_voltage_v": "V_max",
    "battery_max_discharge_current_a": "I_max",
    "battery_max_charge_current_a": "I_chg_min",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--known", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    profile_path = Path(args.profile).resolve()
    known_path = Path(args.known).resolve()
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    known = yaml.safe_load(known_path.read_text(encoding="utf-8")) or {}
    parameters = known.get("parameters", {}) or {}
    model = profile.setdefault("model", {})
    applied = []
    for source_key, model_key in MAPPING.items():
        item = parameters.get(source_key)
        if not isinstance(item, dict) or item.get("value") is None:
            raise ValueError(f"known parameter is missing: {source_key}")
        model[model_key] = float(item["value"])
        applied.append({
            "known_key": source_key,
            "model_key": model_key,
            "value": float(item["value"]),
            "uncertainty": item.get("uncertainty"),
            "source_id": str(item.get("source_id", "")),
        })
    # Frontal area alone is not CdA; retain it as evidence instead of silently
    # assuming a drag coefficient.
    meta = profile.setdefault("meta", {})
    meta["known_parameters_applied_utc"] = datetime.now(timezone.utc).isoformat()
    meta["known_parameters_sha256"] = hashlib.sha256(known_path.read_bytes()).hexdigest()
    meta["known_parameters_applied"] = applied
    meta["known_parameters_note"] = "CdA, Crr, map shapes, and thermal dynamics remain unidentified"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(profile, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"known constants applied to new profile: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
