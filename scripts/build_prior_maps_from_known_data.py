#!/usr/bin/env python3
"""Create conservative initialization maps from explicit engineering priors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import yaml


def _write_matrix(path: Path, columns: list[float], rows: list[tuple[float, list[float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([""] + columns)
        for index, values in rows:
            writer.writerow([index] + values)


def _efficiency_map(speeds, torques, nominal: float, *, mode_gain: float = 0.0):
    rows = []
    max_speed = max(speeds) or 1.0
    max_torque = max(torques) or 1.0
    for speed in speeds:
        values = []
        for torque in torques:
            load = 0.5 * (speed / max_speed + torque / max_torque)
            low_load_loss = 0.10 * math.exp(-4.0 * load)
            edge_loss = 0.04 * (speed / max_speed) ** 2 + 0.03 * (torque / max_torque) ** 2
            values.append(round(max(0.45, min(0.98, nominal + mode_gain - low_load_loss - edge_loss)), 8))
        rows.append((speed, values))
    return rows


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    project = Path(args.project).resolve()
    known_path = project / "data/known/vehicle_parameters.yaml"
    priors_path = project / "data/known/engineering_map_priors.yaml"
    known = yaml.safe_load(known_path.read_text(encoding="utf-8")) or {}
    payload = yaml.safe_load(priors_path.read_text(encoding="utf-8")) or {}
    priors = payload.get("priors", {})
    required = [
        "drive_efficiency_nominal", "regen_efficiency_nominal", "panel_efficiency_nominal",
        "mppt_efficiency_nominal", "pack_resistance_ohm_nominal", "pack_ocv_empty_v",
        "pack_ocv_full_v", "drive_speed_grid_ms", "torque_grid_nm",
        "irradiance_grid_wm2", "temperature_grid_c", "soc_grid",
    ]
    missing = [key for key in required if key not in priors]
    if missing:
        raise ValueError("engineering priors are missing: " + ", ".join(missing))
    outputs = {
        "drive_eff_map.csv", "regen_eff_map.csv", "drive_eff_map_eco.csv",
        "drive_eff_map_power.csv", "regen_eff_map_eco.csv", "regen_eff_map_power.csv",
        "rint_map.csv", "panel_eff_map.csv", "mppt_eff_map.csv", "ocv_soc_curve.csv",
    }
    maps_dir = project / "maps/prior"
    existing = [maps_dir / name for name in outputs if (maps_dir / name).is_file() and (maps_dir / name).stat().st_size > 40]
    if existing and not args.force:
        raise FileExistsError("non-empty maps already exist; inspect them or rerun with --force")
    speeds = [float(value) for value in priors["drive_speed_grid_ms"]]
    torques = [float(value) for value in priors["torque_grid_nm"]]
    drive = float(priors["drive_efficiency_nominal"])
    regen = float(priors["regen_efficiency_nominal"])
    map_rows = {
        "drive_eff_map.csv": _efficiency_map(speeds, torques, drive),
        "drive_eff_map_eco.csv": _efficiency_map(speeds, torques, drive, mode_gain=0.01),
        "drive_eff_map_power.csv": _efficiency_map(speeds, torques, drive, mode_gain=-0.015),
        "regen_eff_map.csv": _efficiency_map(speeds, torques, regen),
        "regen_eff_map_eco.csv": _efficiency_map(speeds, torques, regen, mode_gain=0.01),
        "regen_eff_map_power.csv": _efficiency_map(speeds, torques, regen, mode_gain=-0.015),
    }
    for name, rows in map_rows.items():
        _write_matrix(maps_dir / name, torques, rows)

    temperatures = [float(value) for value in priors["temperature_grid_c"]]
    irradiance = [float(value) for value in priors["irradiance_grid_wm2"]]
    panel_nominal = float(priors["panel_efficiency_nominal"])
    panel_rows = []
    mppt_rows = []
    for ghi in irradiance:
        panel_rows.append((ghi, [max(0.0, panel_nominal * (1.0 - 0.0045 * (temp - 25.0))) if ghi > 0 else 0.0 for temp in temperatures]))
        mppt_rows.append((ghi, [max(0.0, min(0.99, float(priors["mppt_efficiency_nominal"]) - 0.00015 * abs(temp - 25.0))) if ghi > 0 else 0.60 for temp in temperatures]))
    _write_matrix(maps_dir / "panel_eff_map.csv", temperatures, panel_rows)
    _write_matrix(maps_dir / "mppt_eff_map.csv", temperatures, mppt_rows)

    soc_grid = [float(value) for value in priors["soc_grid"]]
    resistance = float(priors["pack_resistance_ohm_nominal"])
    rint_rows = []
    for temp in temperatures:
        values = [resistance * (1.0 + 0.6 * abs(soc - 0.55)) * (1.0 + 0.012 * abs(temp - 25.0)) for soc in soc_grid]
        rint_rows.append((temp, values))
    _write_matrix(maps_dir / "rint_map.csv", soc_grid, rint_rows)

    empty_v = float(priors["pack_ocv_empty_v"])
    full_v = float(priors["pack_ocv_full_v"])
    with (maps_dir / "ocv_soc_curve.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["soc", "ocv_v"])
        for index in range(101):
            soc = index / 100.0
            writer.writerow([soc, empty_v + (full_v - empty_v) * (0.12 * math.sqrt(soc) + 0.88 * soc)])

    files = []
    for name in sorted(outputs):
        path = maps_dir / name
        files.append({"path": str(path), "sha256": _digest(path), "size_bytes": path.stat().st_size})
    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "prior_only_not_operationally_validated",
        "vehicle_id": known.get("vehicle_id", ""),
        "known_data_sha256": _digest(known_path),
        "engineering_priors_sha256": _digest(priors_path),
        "operationally_validated": False,
        "files": files,
    }
    output = project / "outputs/workflow/prior_map_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
