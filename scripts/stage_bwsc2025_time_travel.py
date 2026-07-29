#!/usr/bin/env python3
"""Manually stage one evidence class at a time into the BWSC2025 SILS project."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path

import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "project_packages" / "bwsc2025_time_travel_sils"
SOURCE = ROOT / "project_packages" / "bwsc2025_fitted_mle13_grounded_segmented"
STATE = PROJECT / "outputs" / "workflow" / "staging_manifest.json"


GROUPS = {
    "route": {
        "data/route/bwsc2025_fitted_mle8_mass235_mapfit_route_waypoints.csv": "data/route/bwsc2025_route_waypoints.csv",
        "data/route/bwsc2025_fitted_mle8_mass235_mapfit_route_profile.csv": "data/route/bwsc2025_route_profile.csv",
        "data/route/bwsc2025_fitted_mle8_mass235_mapfit_speed_profile.csv": "data/route/bwsc2025_speed_profile.csv",
        "docs/official/2025_route_notes.pdf": "docs/source/2025_route_notes.pdf",
    },
    "weather": {
        "data/weather/bwsc2025_nominal_fullcourse_weather_grid.csv": "data/weather/bwsc2025_forecast_1h_grid.csv",
        "data/weather/bwsc2025_observed_weather_10min.csv": "data/weather/bwsc2025_observed_weather_10min.csv",
        "data/weather/bwsc2025_route_history_10min.csv": "data/weather/bwsc2025_route_history_10min.csv",
    },
    "race-rules": {
        "data/race/bwsc2025_actual_drive_schedule.yaml": "data/race/bwsc2025_actual_drive_schedule.yaml",
        "data/race/bwsc2025_actual_stops.yaml": "data/race/bwsc2025_actual_stops.yaml",
    },
    "privileged-log": {
        "data/observed/bwsc2025_observed_log_5s.csv": "data/privileged/bwsc2025_observed_log_5s.csv",
        "data/observed/bwsc2025_replay_validation_5s.csv": "data/privileged/bwsc2025_replay_validation_5s.csv",
    },
    "reference-fit": {
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map.csv": "maps/reference_fit/drive_eff_map.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map.csv": "maps/reference_fit/regen_eff_map.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/Rint_T_by_soc_fitted_grounded.csv": "maps/reference_fit/rint_map.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/panel_eff_map.csv": "maps/reference_fit/panel_eff_map.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/mppt_eff_map.csv": "maps/reference_fit/mppt_eff_map.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map_eco.csv": "maps/reference_fit/drive_eff_map_eco.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map_power.csv": "maps/reference_fit/drive_eff_map_power.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map_eco.csv": "maps/reference_fit/regen_eff_map_eco.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map_power.csv": "maps/reference_fit/regen_eff_map_power.csv",
        "outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/ocv_soc_curve.csv": "maps/reference_fit/ocv_soc_curve.csv",
    },
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def make_writable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IWRITE | stat.S_IWUSR)


def remove_readonly(_func, raw_path, _exc_info) -> None:
    path = Path(raw_path)
    make_writable(path)
    if path.is_dir():
        path.rmdir()
    else:
        path.unlink()


def load_state() -> dict:
    if not STATE.is_file():
        return {"schema_version": 1, "groups": {}}
    return json.loads(STATE.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def accept_known_data() -> dict:
    paths = [
        PROJECT / "data/known/vehicle_parameters.yaml",
        PROJECT / "data/known/component_catalog.csv",
        PROJECT / "data/known/engineering_map_priors.yaml",
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("known-data files are missing: " + ", ".join(missing))
    vehicle = yaml.safe_load(paths[0].read_text(encoding="utf-8")) or {}
    unresolved = []
    for name, item in (vehicle.get("parameters", {}) or {}).items():
        if not isinstance(item, dict) or item.get("value") is None or not str(item.get("source_id", "")).strip():
            unresolved.append(name)
    if unresolved:
        raise ValueError("known parameters are unresolved: " + ", ".join(unresolved))
    return {
        "accepted_utc": datetime.now(timezone.utc).isoformat(),
        "files": [
            {"path": str(path.relative_to(ROOT)), "sha256": digest(path), "size_bytes": path.stat().st_size}
            for path in paths
        ],
    }


def import_group(name: str, state: dict) -> None:
    records = []
    for source_rel, destination_rel in GROUPS[name].items():
        source = SOURCE / source_rel
        destination = PROJECT / destination_rel
        if not source.is_file():
            raise FileNotFoundError(f"source asset is missing: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        make_writable(destination)
        transformation = "byte_for_byte_copy"
        if name == "route" and destination.name == "bwsc2025_route_profile.csv":
            frame = pd.read_csv(destination)
            frame["slope_pct"] = pd.to_numeric(frame["slope_pct"], errors="coerce").interpolate(
                limit_direction="both"
            )
            frame.to_csv(destination, index=False)
            transformation = "slope_pct_linear_interpolation_for_missing_cells"
        records.append({
            "source": str(source.relative_to(ROOT)),
            "destination": str(destination.relative_to(ROOT)),
            "source_sha256": digest(source),
            "sha256": digest(destination),
            "size_bytes": destination.stat().st_size,
            "transformation": transformation,
        })
    state["groups"][name] = {
        "imported_utc": datetime.now(timezone.utc).isoformat(),
        "files": records,
    }
    save_state(state)


def status(state: dict) -> int:
    report = {"project": str(PROJECT.relative_to(ROOT)), "groups": {}}
    for name, files in GROUPS.items():
        destinations = [PROJECT / value for value in files.values()]
        report["groups"][name] = {
            "complete": all(path.is_file() and path.stat().st_size > 0 for path in destinations),
            "files": [str(path.relative_to(ROOT)) for path in destinations],
        }
    known_marker = PROJECT / "outputs/workflow/known_data_accepted.json"
    report["groups"]["known-data"] = {"complete": known_marker.is_file(), "files": [str(known_marker.relative_to(ROOT))]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(item["complete"] for item in report["groups"].values()) else 1


def reset() -> None:
    for files in GROUPS.values():
        for destination_rel in files.values():
            destination = PROJECT / destination_rel
            if destination.is_file():
                make_writable(destination)
                destination.unlink()
    for generated in (PROJECT / "outputs", PROJECT / "maps/reference_fit", PROJECT / "maps/prior"):
        if generated.exists():
            shutil.rmtree(generated, onerror=remove_readonly)
    print("BWSC2025 staged evidence and generated outputs were removed; authored templates remain.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["accept-known", *GROUPS.keys(), "status", "reset"])
    args = parser.parse_args()
    if args.action == "reset":
        reset()
        return 0
    state = load_state()
    if args.action == "status":
        return status(state)
    if args.action == "accept-known":
        record = accept_known_data()
        marker = PROJECT / "outputs/workflow/known_data_accepted.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        state["groups"]["known-data"] = record
        save_state(state)
    else:
        import_group(args.action, state)
    print(f"completed manual staging action: {args.action}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
