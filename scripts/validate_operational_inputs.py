#!/usr/bin/env python3
"""Fail-closed validator for every user-supplied operational input."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_TOKENS = ("REPLACE_ME", "CHANGEME", "TODO")


def nested(payload: dict, dotted: str):
    value = payload
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def resolve(base: Path, raw) -> Path:
    path = Path(str(raw or ""))
    return path if path.is_absolute() else (base / path).resolve()


def add(errors: list[dict], contract: str, path: Path, message: str) -> None:
    errors.append({"contract": contract, "path": str(path), "message": message})


def validate_csv(name: str, path: Path, rule: dict, errors: list[dict]) -> None:
    if not path.is_file():
        add(errors, name, path, "file does not exist")
        return
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle))
    except Exception as exc:
        add(errors, name, path, f"not readable as UTF-8 comma CSV: {exc}")
        return
    if not header or any("\t" in item or ";" in item for item in header):
        add(errors, name, path, "row 1 must be a comma-separated header")
        return
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:
        add(errors, name, path, f"CSV parse failed: {exc}")
        return
    if len(frame) < int(rule.get("min_rows", 1)):
        add(errors, name, path, f"requires at least {rule.get('min_rows')} data rows; found {len(frame)}")
    required = dict(rule.get("required_columns", {}))
    missing = [column for column in required if column not in frame.columns]
    if missing:
        add(errors, name, path, f"missing columns: {missing}")
        return
    for column, spec in required.items():
        series = frame[column]
        if spec.get("type") == "datetime_utc":
            raw = series.astype(str)
            parsed = pd.to_datetime(raw, utc=True, errors="coerce")
            invalid = int(parsed.isna().sum() + (~raw.str.endswith("Z")).sum())
            if invalid:
                add(errors, name, path, f"{column}: {invalid} values are not RFC3339 UTC ending in Z")
                continue
            values = parsed.astype("int64").to_numpy()
            interval_values = values[1:] - values[:-1]
            if rule.get("allow_spatiotemporal_grid", False):
                distance_column = next(
                    (candidate for candidate in rule.get("distance_columns", []) if candidate in frame.columns),
                    "",
                )
                if distance_column:
                    distances = pd.to_numeric(frame[distance_column], errors="coerce")
                    if distances.isna().any():
                        add(errors, name, path, f"{distance_column}: blank or non-numeric grid coordinates")
                    coordinates = frame.assign(_parsed_time=parsed, _distance=distances)
                    if coordinates.duplicated(["_parsed_time", "_distance"]).any():
                        add(errors, name, path, f"({column}, {distance_column}) grid coordinates must be unique")
                    expected_distances = set(distances.dropna().astype(float))
                    incomplete_groups = 0
                    unsorted_groups = 0
                    for _, group in coordinates.groupby("_parsed_time", sort=False):
                        group_distances = group["_distance"].astype(float)
                        if set(group_distances) != expected_distances:
                            incomplete_groups += 1
                        if len(group_distances) > 1 and (group_distances.diff().dropna() <= 0).any():
                            unsorted_groups += 1
                    if incomplete_groups:
                        add(
                            errors,
                            name,
                            path,
                            f"incomplete rectangular time-distance grid at {incomplete_groups} time groups",
                        )
                    if unsorted_groups:
                        add(
                            errors,
                            name,
                            path,
                            f"{distance_column}: coordinates must be strictly increasing within each time group",
                        )
                    if len(values) > 1 and (interval_values < 0).any():
                        add(errors, name, path, f"{column}: grid time groups must be nondecreasing")
                    unique_values = pd.Series(values).drop_duplicates().to_numpy()
                    interval_values = unique_values[1:] - unique_values[:-1]
                elif len(values) > 1 and (interval_values <= 0).any():
                    add(errors, name, path, f"{column}: timestamps must be strictly increasing")
            elif len(values) > 1 and (interval_values <= 0).any():
                add(errors, name, path, f"{column}: timestamps must be strictly increasing")
            max_interval = rule.get("max_median_interval_sec")
            if max_interval and len(interval_values) > 0:
                median = float(pd.Series(interval_values).median() / 1e9)
                if median > float(max_interval):
                    add(errors, name, path, f"median interval {median:.3f}s exceeds {max_interval}s")
            continue
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.isna().any():
            add(errors, name, path, f"{column}: blank or non-numeric values are forbidden")
            continue
        if "min" in spec and (numeric < float(spec["min"])).any():
            add(errors, name, path, f"{column}: value below {spec['min']} {spec.get('unit', '')}")
        if "min_exclusive" in spec and (numeric <= float(spec["min_exclusive"])).any():
            add(errors, name, path, f"{column}: value must exceed {spec['min_exclusive']}")
        if "max" in spec and (numeric > float(spec["max"])).any():
            add(errors, name, path, f"{column}: value above {spec['max']} {spec.get('unit', '')}")
        delta = numeric.diff().dropna()
        if spec.get("monotonic") == "strictly_increasing" and (delta <= 0).any():
            add(errors, name, path, f"{column}: values must be strictly increasing")
        if spec.get("monotonic") == "nondecreasing" and (delta < 0).any():
            add(errors, name, path, f"{column}: values must be nondecreasing")


def validate_map(path: Path, errors: list[dict]) -> None:
    if not path.is_file():
        add(errors, "map", path, "map file does not exist")
        return
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        add(errors, "map", path, f"map parse failed: {exc}")
        return
    if frame.shape[0] < 2 or frame.shape[1] < 2:
        add(errors, "map", path, "map requires at least 2 data rows and 2 columns")
    if frame.apply(pd.to_numeric, errors="coerce").iloc[:, 1:].isna().any().any():
        add(errors, "map", path, "map value cells must be finite numeric values")


def validate_known_input(path: Path, errors: list[dict]) -> None:
    if not path.is_file():
        add(errors, "known_inputs", path, "required known-input file does not exist")
        return
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        add(errors, "known_inputs", path, f"known-input file is not readable as UTF-8: {exc}")
        return
    placeholders = [token for token in PLACEHOLDER_TOKENS if token in text]
    if placeholders:
        add(errors, "known_inputs", path, f"unresolved placeholders: {placeholders}")
    if path.suffix.lower() == ".csv":
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig")
        except Exception as exc:
            add(errors, "known_inputs", path, f"known-input CSV parse failed: {exc}")
            return
        if frame.empty:
            add(errors, "known_inputs", path, "at least one reviewed data row is required")
        if frame.columns.duplicated().any():
            add(errors, "known_inputs", path, "duplicate header names are forbidden")
        return
    try:
        payload = yaml.safe_load(text)
    except Exception as exc:
        add(errors, "known_inputs", path, f"known-input YAML parse failed: {exc}")
        return
    if not isinstance(payload, dict):
        add(errors, "known_inputs", path, "known-input YAML top level must be a mapping")
        return
    if path.name == "vehicle_parameters.yaml":
        if not str(payload.get("vehicle_id", "")).strip():
            add(errors, "known_inputs", path, "vehicle_id is required")
        parameters = payload.get("parameters")
        if not isinstance(parameters, dict) or not parameters:
            add(errors, "known_inputs", path, "parameters must contain declared known or null values")
        else:
            for name, entry in parameters.items():
                if (
                    not isinstance(entry, dict)
                    or "value" not in entry
                    or "uncertainty" not in entry
                    or "source_id" not in entry
                ):
                    add(
                        errors,
                        "known_inputs",
                        path,
                        f"parameters.{name} requires value, uncertainty, and source_id fields",
                    )
                    continue
                if not str(entry.get("source_id", "")).strip():
                    add(
                        errors,
                        "known_inputs",
                        path,
                        f"parameters.{name}.source_id must identify a datasheet, measurement, or explicit unknown",
                    )


def validate(profile_path: Path, phase: str, contract_path: Path) -> dict:
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    rules = yaml.safe_load(contract_path.read_text(encoding="utf-8")) or {}
    base = profile_path.parent
    errors: list[dict] = []
    manifest_path = base / "data/identification/identification_manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {} if manifest_path.is_file() else {}
    for name, rule in dict(rules.get("contracts", {})).items():
        if phase not in rule.get("phases", []):
            continue
        raw = nested(profile, rule["profile_key"]) if "profile_key" in rule else nested(manifest, rule["manifest_key"])
        validate_csv(name, resolve(base, raw), rule, errors)
    if phase in rules.get("maps", {}).get("phases", []):
        for key in rules["maps"]["profile_keys"]:
            validate_map(resolve(base, nested(profile, key)), errors)
    if phase in rules.get("yaml", {}).get("phases", []):
        for key in rules["yaml"]["profile_keys"]:
            path = resolve(base, nested(profile, key))
            try:
                value = yaml.safe_load(path.read_text(encoding="utf-8"))
                if not isinstance(value, dict):
                    raise ValueError("top level must be a mapping")
            except Exception as exc:
                add(errors, "yaml", path, f"invalid YAML: {exc}")
    if phase in rules.get("known_inputs", {}).get("phases", []):
        for raw in rules["known_inputs"]["files"]:
            path = resolve(base, raw)
            validate_known_input(path, errors)
    model = profile.get("model", {})
    if phase in {"plan", "race"}:
        zero_model = [key for key in ("m", "CdA", "Crr", "E_nom_Wh") if float(model.get(key, 0.0) or 0.0) <= 0.0]
        if zero_model:
            add(errors, "model", profile_path, f"positive fitted values required: {zero_model}")
        schedule = resolve(base, nested(profile, "paths.drive_schedule_yaml"))
        if schedule.is_file():
            schedule_cfg = yaml.safe_load(schedule.read_text(encoding="utf-8")) or {}
            if not schedule_cfg.get("deny_by_default", False):
                add(errors, "schedule", schedule, "deny_by_default must be true for operation")
            if not schedule_cfg.get("drive_windows") and not schedule_cfg.get("daily_windows"):
                add(errors, "schedule", schedule, "at least one drive window is required")
    report = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "profile": str(profile_path),
        "phase": phase,
        "gate_pass": not errors,
        "error_count": len(errors),
        "errors": errors,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--phase", required=True, choices=("known", "identify", "plan", "race"))
    parser.add_argument("--contract", default=str(ROOT / "config/operational_data_contracts.yaml"))
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    report = validate(Path(args.profile).resolve(), args.phase, Path(args.contract).resolve())
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
