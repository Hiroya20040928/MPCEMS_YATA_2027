#!/usr/bin/env python3
"""Perform a reproducible static and profile-contract audit of solar code."""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("mpc_solarcar", "launch", "scripts")
SOLAR_LAUNCHES = (
    "launch/solarcar_sim.launch.py",
    "launch/solar_measurement.launch.py",
    "launch/solar_race_live.launch.py",
    "launch/solar_race_live_wifi.launch.py",
    "launch/solar_race_live_wifi_sils.launch.py",
    "mpc_solarcar/live_launch.py",
)
PRIMARY_PROFILES = (
    "config/solar/bwsc_2027_demo.yaml",
    "project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile.yaml",
    "project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_dcir_uncertain_terminal.yaml",
    "project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml",
    "project_packages/bwsc2027_template/profile.yaml",
    "project_packages/other_template/profile.yaml",
    "project_packages/bwsc2025_time_travel_sils/profile.yaml",
)
FORBIDDEN_SOLAR_TERMS = re.compile(r"\b(passo|magnetic|obd|maf|fuel)\b", re.IGNORECASE)
ENTRY_RE = re.compile(
    r"""["'](?P<name>[A-Za-z0-9_]+)\s*=\s*(?P<module>[A-Za-z0-9_.]+):(?P<function>[A-Za-z0-9_]+)["']"""
)
EXECUTABLE_RE = re.compile(r"""executable\s*=\s*["']([^"']+)["']""")


@dataclass
class Finding:
    severity: str
    check: str
    path: str
    detail: str


def add(findings: list[Finding], severity: str, check: str, path: Path | str, detail: str) -> None:
    raw = Path(path)
    try:
        display = raw.resolve().relative_to(ROOT).as_posix()
    except (OSError, ValueError):
        display = str(path).replace("\\", "/")
    findings.append(Finding(severity, check, display, detail))


def python_files() -> list[Path]:
    files: list[Path] = []
    for dirname in CODE_DIRS:
        files.extend(
            path
            for path in (ROOT / dirname).rglob("*.py")
            if "__pycache__" not in path.parts
        )
    return sorted(set(files))


def audit_python(findings: list[Finding]) -> tuple[int, dict[str, ast.Module]]:
    trees: dict[str, ast.Module] = {}
    for path in python_files():
        rel = path.relative_to(ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8-sig")
            trees[rel] = ast.parse(text, filename=rel)
        except (OSError, UnicodeError, SyntaxError) as exc:
            add(findings, "ERROR", "python_parse", path, str(exc))
    add(findings, "PASS", "python_parse", ".", f"{len(trees)} Python files parsed")
    return len(trees), trees


def setup_entries() -> dict[str, tuple[str, str]]:
    text = (ROOT / "setup.py").read_text(encoding="utf-8")
    return {
        match.group("name"): (match.group("module"), match.group("function"))
        for match in ENTRY_RE.finditer(text)
    }


def audit_launch_contracts(findings: list[Finding], trees: dict[str, ast.Module]) -> None:
    entries = setup_entries()
    used: set[str] = set()
    for raw in SOLAR_LAUNCHES:
        path = ROOT / raw
        if not path.is_file():
            add(findings, "ERROR", "solar_launch_exists", path, "missing launch source")
            continue
        text = path.read_text(encoding="utf-8")
        used.update(EXECUTABLE_RE.findall(text))
        match = FORBIDDEN_SOLAR_TERMS.search(text)
        if match:
            add(findings, "ERROR", "solar_scope", path, f"forbidden solar dependency: {match.group(0)}")

    for name in sorted(used):
        entry = entries.get(name)
        if entry is None:
            add(findings, "ERROR", "launch_entrypoint", "setup.py", f"{name} is launched but has no console entry")
            continue
        module, function = entry
        module_path = ROOT / (module.replace(".", "/") + ".py")
        rel = module_path.relative_to(ROOT).as_posix() if module_path.is_file() else ""
        tree = trees.get(rel)
        functions = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        } if tree is not None else set()
        if tree is None or function not in functions:
            add(findings, "ERROR", "launch_entrypoint", module_path, f"{name} target {function} is missing")
        else:
            add(findings, "PASS", "launch_entrypoint", module_path, f"{name} -> {module}:{function}")

    solar_runtime = [
        ROOT / "mpc_solarcar" / "telemetry_text_bridge_node.py",
        ROOT / "mpc_solarcar" / "speed_command_bridge_node.py",
        ROOT / "mpc_solarcar" / "solar_logger_node.py",
        ROOT / "mpc_solarcar" / "solar_preflight_node.py",
    ]
    for path in solar_runtime:
        text = path.read_text(encoding="utf-8")
        match = FORBIDDEN_SOLAR_TERMS.search(text)
        if match:
            add(findings, "ERROR", "solar_scope", path, f"forbidden solar dependency: {match.group(0)}")
    add(findings, "PASS", "solar_scope", ".", "solar launch/runtime sources contain no PASSO, magnetic, OBD, MAF, or fuel dependency")


def nested(cfg: dict, *keys: str, default=None):
    value = cfg
    for key in keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key, default)
    return value


def audit_profile(findings: list[Finding], path: Path) -> None:
    if not path.is_file():
        add(findings, "ERROR", "profile_exists", path, "missing")
        return
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except Exception as exc:
        add(findings, "ERROR", "profile_parse", path, str(exc))
        return

    soc0 = float(nested(cfg, "simulation", "soc0", default=0.0))
    soc_max = float(nested(cfg, "model", "soc_max", default=1.0))
    if soc0 > soc_max + 1.0e-12:
        add(findings, "ERROR", "soc_contract", path, f"simulation.soc0={soc0} > model.soc_max={soc_max}")
    else:
        add(findings, "PASS", "soc_contract", path, f"soc0={soc0} <= soc_max={soc_max}")

    p_aux = float(nested(cfg, "model", "P_aux", default=0.0))
    p_stopped = float(nested(cfg, "model", "P_aux_stopped", default=p_aux))
    p_night = float(nested(cfg, "model", "P_aux_night", default=0.0))
    aux_init = float(nested(cfg, "live", "autocal", "aux_power_w_init", default=p_aux))
    if abs(aux_init - p_aux) > 0.25:
        add(findings, "ERROR", "aux_contract", path, f"autocal={aux_init} W differs from model={p_aux} W")
    elif abs(p_stopped - p_aux) > 0.25:
        add(findings, "ERROR", "aux_contract", path, f"daytime stop={p_stopped} W differs from active={p_aux} W")
    elif abs(p_night) > 1.0e-9:
        add(findings, "ERROR", "aux_contract", path, f"night auxiliary is not zero: {p_night} W")
    else:
        add(findings, "PASS", "aux_contract", path, f"driving/day-stop={p_aux} W, night=0 W")

    wifi = nested(cfg, "live", "wifi_bridge", default={}) or {}
    expected = {
        "timestamp_required": True,
        "max_packet_age_sec": 5.0,
        "max_future_skew_sec": 2.0,
        "max_out_of_order_sec": 0.0,
    }
    mismatches = [f"{key}={wifi.get(key)!r}" for key, value in expected.items() if wifi.get(key) != value]
    if mismatches:
        add(findings, "ERROR", "wifi_time_contract", path, ", ".join(mismatches))
    else:
        add(findings, "PASS", "wifi_time_contract", path, "UTC required; age/future/order gates enabled")

    if "bwsc2025_fitted_mle13" in path.as_posix():
        q_nom_ah = float(nested(cfg, "model", "Q_nom_Ah", default=0.0))
        if q_nom_ah <= 0.0:
            add(findings, "ERROR", "soc_state_contract", path, "fitted OCV-SoC profile requires model.Q_nom_Ah > 0")
        else:
            add(findings, "PASS", "soc_state_contract", path, f"charge SoC with Q_nom_Ah={q_nom_ah}")
        race_km = float(nested(cfg, "mpc", "race_km", default=0.0))
        horizon_km = float(nested(cfg, "mpc", "upper_horizon_km", default=0.0))
        if abs(race_km - 3026.9) > 1.0e-6 or horizon_km + 1.0e-6 < race_km:
            add(findings, "ERROR", "full_course_contract", path, f"race={race_km}, horizon={horizon_km}")
        else:
            add(findings, "PASS", "full_course_contract", path, f"full course={race_km} km")


def audit_blank_templates(findings: list[Finding]) -> None:
    strict_blank_distribution = (ROOT / "solarcar_blank_manifest.json").is_file()
    for name in ("bwsc2027_template", "other_template"):
        root = ROOT / "project_packages" / name
        files = [
            *(root / "data" / "route").glob("*.csv"),
            *(root / "data" / "weather").glob("*.csv"),
            *(root / "maps").glob("*.csv"),
        ]
        if strict_blank_distribution:
            files.extend((root / "data" / "identification" / "raw").glob("*.csv"))
        populated: list[str] = []
        for path in files:
            if not path.is_file():
                populated.append(f"missing:{path.name}")
                continue
            nonempty = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if len(nonempty) > 1:
                populated.append(f"{path.name}:{len(nonempty)} lines")
        if populated:
            add(findings, "ERROR", "blank_template", root, ", ".join(populated))
        else:
            add(findings, "PASS", "blank_template", root, f"{len(files)} route/weather/map/replay files are schema-only")


def audit_release_skeleton(findings: list[Finding]) -> None:
    ledger_path = ROOT / "config" / "release_feature_status.yaml"
    try:
        ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        add(findings, "ERROR", "release_feature_ledger", ledger_path, str(exc))
        return
    placeholders = list(ledger.get("placeholders", []) or [])
    missing = [
        str(item.get("path", ""))
        for item in placeholders
        if not (ROOT / str(item.get("path", ""))).is_file()
    ]
    if missing:
        add(findings, "ERROR", "release_feature_ledger", ledger_path, f"missing placeholders: {missing}")
    else:
        add(
            findings,
            "PASS",
            "release_feature_ledger",
            ledger_path,
            f"{len(placeholders)} unreleased roles have fail-closed placeholders",
        )

    tutorial_required = (
        "Tutorial.ps1",
        "scripts/tutorial_mode.py",
        "docs/tutorial/README.md",
        "docs/tutorial/solar_mpc_tutorial_ja.tex",
        "docs/tutorial/solar_mpc_tutorial_ja.pdf",
        "tutorial/assets/tutorial_project/profile.yaml",
        "tutorial/assets/tutorial_project/data/weather/forecast_10min.csv",
        "tutorial/assets/tutorial_project/maps/drive_eff_map.csv",
    )
    tutorial_missing = [raw for raw in tutorial_required if not (ROOT / raw).is_file()]
    if tutorial_missing:
        add(findings, "ERROR", "tutorial_skeleton", ROOT / "tutorial", f"missing: {tutorial_missing}")
    else:
        add(
            findings,
            "PASS",
            "tutorial_skeleton",
            ROOT / "tutorial",
            "Japanese TeX/PDF guide, runner, and complete synthetic project are present",
        )

    onboarding_required = (
        "scripts/create_vehicle_project.py",
        "scripts/check_vehicle_project_readiness.py",
        "config/operational_data_contracts.yaml",
        "templates/input_template_manifest.yaml",
        "templates/README_ja.md",
        "project_packages/bwsc2027_template/data/known/vehicle_parameters.yaml",
        "project_packages/bwsc2027_template/data/known/component_catalog.csv",
        "project_packages/bwsc2027_template/data/known/sensor_catalog.csv",
        "project_packages/other_template/data/known/vehicle_parameters.yaml",
    )
    onboarding_missing = [raw for raw in onboarding_required if not (ROOT / raw).is_file()]
    if onboarding_missing:
        add(
            findings,
            "ERROR",
            "vehicle_project_onboarding",
            ROOT / "project_packages",
            f"missing: {onboarding_missing}",
        )
    else:
        add(
            findings,
            "PASS",
            "vehicle_project_onboarding",
            ROOT / "project_packages",
            "non-destructive project initializer, readiness gate, contracts, and both blank projects are present",
        )


def write_report(output_dir: Path, python_count: int, findings: list[Finding]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    counts = {level: sum(item.severity == level for item in findings) for level in ("PASS", "WARN", "ERROR")}
    payload = {
        "generated_utc": now,
        "python_files_parsed": python_count,
        "counts": counts,
        "findings": [asdict(item) for item in findings],
    }
    (output_dir / "solar_package_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Solar package static audit",
        "",
        f"- Generated UTC: {now}",
        f"- Python files parsed: {python_count}",
        f"- PASS/WARN/ERROR: {counts['PASS']}/{counts['WARN']}/{counts['ERROR']}",
        "",
        "| Result | Check | Path | Detail |",
        "|---|---|---|---|",
    ]
    for item in findings:
        detail = item.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {item.severity} | {item.check} | {item.path} | {detail} |")
    (output_dir / "solar_package_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "package_inventory")
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    findings: list[Finding] = []
    count, trees = audit_python(findings)
    audit_launch_contracts(findings, trees)
    blank_distribution = (ROOT / "solarcar_blank_manifest.json").is_file()
    for raw in PRIMARY_PROFILES:
        if blank_distribution and "bwsc2025_fitted_mle13" in raw:
            add(findings, "PASS", "profile_absent_by_design", ROOT / raw, "blank distribution excludes fitted history")
            continue
        audit_profile(findings, ROOT / raw)
    audit_blank_templates(findings)
    audit_release_skeleton(findings)
    write_report(output_dir, count, findings)
    errors = sum(item.severity == "ERROR" for item in findings)
    print(f"python_files={count} errors={errors} output={output_dir}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
