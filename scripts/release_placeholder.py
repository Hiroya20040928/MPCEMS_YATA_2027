#!/usr/bin/env python3
"""Safe CLI contract for features that have not passed the release gate."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


ROLE_BY_FILENAME = {
    "promote_identification_run.py": "identification_promotion",
    "check_model_validation_gate.py": "independent_model_validation",
    "enrich_replay_weather_components.py": "historical_weather_enrichment",
    "audit_identification_residuals.py": "residual_audit",
    "compare_identification_runs.py": "identification_run_comparison",
    "create_operational_fine_profile.py": "operational_profile_generation",
    "check_policy_weather_input.py": "policy_weather_gate",
    "gpu_upper_policy_search.py": "gpu_policy_search",
    "validate_gpu_upper_policy_candidates.py": "gpu_candidate_validation",
    "run_upper_mesh_convergence.py": "mesh_convergence",
    "generate_gpu_acceptance_report.py": "gpu_acceptance_report",
    "generate_execution_dependency_manifest.py": "execution_dependency_manifest",
    "audit_execution_dependency_manifest.py": "execution_dependency_audit",
    "package_execution_dependencies.py": "execution_dependency_packaging",
    "import_bom_satellite_solar.py": "bom_weather_import",
    "normalize_bwsc2025_field_evidence.py": "field_evidence_normalization",
}


def build_payload(role: str, *, tutorial: bool, program: str) -> dict:
    return {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "program": program,
        "role": role,
        "release_status": "tutorial_placeholder",
        "tutorial_mode": bool(tutorial),
        "operational": False,
        "adoption_allowed": False,
        "message_ja": (
            "チュートリアル用の契約成果物です。本番判定には使用できません。"
            if tutorial
            else "この機能は本番昇格前のため、配布版では安全停止しました。"
        ),
    }


def run_placeholder(role: str | None = None, argv: list[str] | None = None) -> int:
    program = Path(sys.argv[0]).name
    resolved_role = role or ROLE_BY_FILENAME.get(program, Path(program).stem)
    parser = argparse.ArgumentParser(
        description="本番未昇格機能の安全停止型ダミーCLI"
    )
    parser.add_argument("--tutorial", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--role", default=resolved_role)
    args, unknown = parser.parse_known_args(argv)

    payload = build_payload(args.role, tutorial=args.tutorial, program=program)
    payload["ignored_arguments"] = unknown
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0 if args.tutorial else 2


def main() -> None:
    raise SystemExit(run_placeholder())


if __name__ == "__main__":
    main()
