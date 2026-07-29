#!/usr/bin/env python3
"""Build a stage-by-stage, fail-closed readiness report for one vehicle project."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_historical_replay_input import validate as validate_historical_replay
from scripts.validate_operational_inputs import validate as validate_operational


STAGES = ("known", "identify", "plan", "race", "sils")


def _stage_failure(stage: str, profile_path: Path, message: str) -> dict:
    return {
        "schema_version": 1,
        "profile": str(profile_path),
        "phase": stage,
        "gate_pass": False,
        "error_count": 1,
        "errors": [{"contract": stage, "path": str(profile_path), "message": message}],
    }


def _sils_report(profile_path: Path) -> dict:
    try:
        profile = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
        raw = profile.get("live", {}).get("sils_replay", {}).get("csv_path", "")
        if not str(raw).strip():
            return _stage_failure("sils", profile_path, "live.sils_replay.csv_path is required")
        source = Path(str(raw))
        if not source.is_absolute():
            source = (profile_path.parent / source).resolve()
        result = validate_historical_replay(source)
        result["phase"] = "sils"
        return result
    except Exception as exc:
        return _stage_failure("sils", profile_path, f"SILS validation failed: {exc}")


def build_report(profile_path: Path, phase: str, contract_path: Path) -> dict:
    profile_path = profile_path.resolve()
    selected = STAGES if phase == "all" else (phase,)
    stages = {}
    for stage in selected:
        try:
            stages[stage] = (
                _sils_report(profile_path)
                if stage == "sils"
                else validate_operational(profile_path, stage, contract_path.resolve())
            )
        except Exception as exc:
            stages[stage] = _stage_failure(stage, profile_path, str(exc))
    blocker_count = sum(int(item.get("error_count", len(item.get("errors", [])))) for item in stages.values())
    return {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "profile": str(profile_path),
        "requested_phase": phase,
        "gate_pass": bool(stages) and all(bool(item.get("gate_pass", False)) for item in stages.values()),
        "blocker_count": blocker_count,
        "stages": stages,
    }


def _markdown(report: dict) -> str:
    lines = [
        "# 車両プロジェクト Readiness Report",
        "",
        f"- generated UTC: `{report['generated_utc']}`",
        f"- profile: `{report['profile']}`",
        f"- overall: `{'PASS' if report['gate_pass'] else 'BLOCKED'}`",
        f"- blocker count: `{report['blocker_count']}`",
        "",
        "| Stage | Result | Blockers |",
        "|---|---:|---:|",
    ]
    for stage, item in report["stages"].items():
        lines.append(
            f"| `{stage}` | {'PASS' if item.get('gate_pass') else 'BLOCKED'} | "
            f"{int(item.get('error_count', len(item.get('errors', []))))} |"
        )
    lines.extend(["", "## Blockers", ""])
    blockers = []
    for stage, item in report["stages"].items():
        for error in item.get("errors", []):
            if isinstance(error, dict):
                contract = error.get("contract", "")
                message = error.get("message", "")
                path = error.get("path", "")
            else:
                contract = stage
                message = str(error)
                path = item.get("csv_path", report.get("profile", ""))
            blockers.append(f"- **{stage} / {contract}**: {message} (`{path}`)")
    lines.extend(blockers or ["- なし"])
    lines.extend(
        [
            "",
            "このreportがPASSでも、未昇格solver・model validation・当日preflightの合格を代替しません。",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(report: dict, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    json_text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    markdown_text = _markdown(report)
    versioned_json = output_dir / f"project_readiness_{stamp}.json"
    versioned_markdown = output_dir / f"project_readiness_{stamp}.md"
    latest_json = output_dir / "latest_project_readiness.json"
    latest_markdown = output_dir / "latest_project_readiness.md"
    versioned_json.write_text(json_text, encoding="utf-8")
    versioned_markdown.write_text(markdown_text, encoding="utf-8")
    latest_json.write_text(json_text, encoding="utf-8")
    latest_markdown.write_text(markdown_text, encoding="utf-8")
    return {
        "versioned_json": str(versioned_json),
        "versioned_markdown": str(versioned_markdown),
        "latest_json": str(latest_json),
        "latest_markdown": str(latest_markdown),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--phase", choices=("all", *STAGES), default="all")
    parser.add_argument(
        "--contract",
        default=str(ROOT / "config" / "operational_data_contracts.yaml"),
    )
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()
    profile_path = Path(args.profile).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else profile_path.parent / "outputs" / "readiness"
    )
    report = build_report(profile_path, args.phase, Path(args.contract))
    outputs = write_report(report, output_dir)
    print(json.dumps({**report, "outputs": outputs}, ensure_ascii=False, indent=2))
    return 0 if report["gate_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
