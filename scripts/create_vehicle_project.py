#!/usr/bin/env python3
"""Create a non-destructive vehicle project from a bundled blank template."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_vehicle_project_readiness import build_report, write_report


PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")
ALLOWED_TEMPLATES = ("bwsc2027_template", "other_template")


def _utc_text(raw: str) -> str:
    value = str(raw).strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("start UTC must include Z or an explicit UTC offset")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def create_project(
    *,
    project_name: str,
    vehicle_id: str,
    template_name: str,
    output_root: Path,
    event_name: str,
    timezone_name: str,
    start_utc: str,
    race_km: float,
) -> dict:
    if not PROJECT_NAME_RE.fullmatch(project_name):
        raise ValueError("project-name must be 2-64 ASCII letters, digits, '_' or '-', starting alphanumeric")
    if not str(vehicle_id).strip() or any(char in str(vehicle_id) for char in "\r\n"):
        raise ValueError("vehicle-id must be a non-empty single line")
    if template_name not in ALLOWED_TEMPLATES:
        raise ValueError(f"template must be one of {ALLOWED_TEMPLATES}")
    ZoneInfo(timezone_name)
    start_utc = _utc_text(start_utc)
    race_km = float(race_km)
    if not 0.001 <= race_km <= 10000.0:
        raise ValueError("race-km must be between 0.001 and 10000")

    project_root = (ROOT / "project_packages").resolve()
    output_root = output_root.resolve()
    if not _inside(output_root, project_root):
        raise ValueError(f"output-root must stay inside {project_root}")
    source = project_root / template_name
    destination = output_root / project_name
    if not source.is_dir():
        raise FileNotFoundError(f"template project does not exist: {source}")
    if destination.exists():
        raise FileExistsError(f"destination already exists; no files were changed: {destination}")

    shutil.copytree(source, destination)
    try:
        profile_path = destination / "profile.yaml"
        profile = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
        profile.setdefault("meta", {})["name"] = event_name or project_name
        profile["meta"]["vehicle_id"] = vehicle_id
        profile["meta"]["project_name"] = project_name
        profile.setdefault("runtime", {})["forecast_time_tz"] = timezone_name
        profile.setdefault("simulation", {})["start_utc"] = start_utc
        profile["simulation"]["forecast_start_time_utc"] = start_utc
        profile["simulation"]["output_prefix"] = project_name
        profile.setdefault("live", {})["forecast_time_tz"] = timezone_name
        profile.setdefault("mpc", {})["race_km"] = race_km
        profile_path.write_text(
            yaml.safe_dump(profile, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
            newline="\n",
        )

        known_path = destination / "data" / "known" / "vehicle_parameters.yaml"
        known = yaml.safe_load(known_path.read_text(encoding="utf-8")) or {}
        known["vehicle_id"] = vehicle_id
        known["measurement_date_utc"] = start_utc
        known_path.write_text(
            yaml.safe_dump(known, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
            newline="\n",
        )

        generated_utc = datetime.now(timezone.utc).isoformat()
        manifest = {
            "schema_version": 1,
            "generated_utc": generated_utc,
            "project_name": project_name,
            "vehicle_id": vehicle_id,
            "event_name": event_name or project_name,
            "template_source": template_name,
            "profile": "profile.yaml",
            "timezone": timezone_name,
            "start_utc": start_utc,
            "race_km": race_km,
            "operational_adoption": False,
            "next_command": (
                f"python scripts/check_vehicle_project_readiness.py "
                f"--profile project_packages/{project_name}/profile.yaml --phase all"
            ),
        }
        manifest_path = destination / "project_manifest.yaml"
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
            newline="\n",
        )

        contract = ROOT / "config" / "operational_data_contracts.yaml"
        readiness = build_report(profile_path, "all", contract)
        readiness_outputs = write_report(readiness, destination / "outputs" / "readiness")
    except Exception:
        shutil.rmtree(destination)
        raise

    return {
        "project_dir": str(destination),
        "profile": str(profile_path),
        "project_manifest": str(manifest_path),
        "initial_readiness_gate_pass": bool(readiness["gate_pass"]),
        "initial_blocker_count": int(readiness["blocker_count"]),
        "readiness_outputs": readiness_outputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-name", required=True)
    parser.add_argument("--vehicle-id", required=True)
    parser.add_argument("--template", choices=ALLOWED_TEMPLATES, default="bwsc2027_template")
    parser.add_argument("--output-root", default=str(ROOT / "project_packages"))
    parser.add_argument("--event-name", default="")
    parser.add_argument("--timezone", default="Australia/Darwin")
    parser.add_argument("--start-utc", default="2027-01-01T00:00:00Z")
    parser.add_argument("--race-km", type=float, default=3035.5)
    args = parser.parse_args()
    try:
        result = create_project(
            project_name=args.project_name,
            vehicle_id=args.vehicle_id,
            template_name=args.template,
            output_root=Path(args.output_root),
            event_name=args.event_name,
            timezone_name=args.timezone,
            start_utc=args.start_utc,
            race_km=args.race_km,
        )
    except Exception as exc:
        print(json.dumps({"created": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps({"created": True, **result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
