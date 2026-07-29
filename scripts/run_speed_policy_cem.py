#!/usr/bin/env python3
"""Generate a CPU-CEM speed-policy candidate without claiming acceptance."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    profile = Path(args.profile).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    gate = output / "plan_input_gate.json"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_operational_inputs.py"), "--profile", str(profile), "--phase", "plan", "--output", str(gate)],
        check=True,
        cwd=ROOT,
    )
    summary_path = output / "cem_candidate_summary.json"
    plan_path = output / "cem_candidate_speed_policy.csv"
    command = [
        sys.executable,
        str(ROOT / "scripts/solar_sim.py"),
        "--profile_yaml", str(profile),
        "--out_csv", str(output / "cem_candidate_simulation.csv"),
        "--out_detail_csv", str(output / "cem_candidate_detail.csv.gz"),
        "--out_plan_csv", str(plan_path),
        "--summary_json", str(summary_path),
        "--report_html", str(output / "cem_candidate_report.html"),
        "--resolved_yaml", str(output / "cem_candidate_resolved.yaml"),
        "--latest_manifest_json", str(output / "cem_candidate_latest.json"),
        "--override", "mpc.upper_mode=distance",
        "--override", "mpc.upper_global_search_enabled=1",
        "--override", "mpc.upper_global_search_mode=always",
        "--override", "simulation.auto_version_outputs=false",
    ]
    subprocess.run(command, check=True, cwd=ROOT)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    diagnostics = list(summary.get("upper_solver_diagnostics", []))
    candidate_gate = bool(
        summary.get("finish_reached")
        and summary.get("upper_solver_all_success")
        and summary.get("upper_selected_mission_feasible_all")
        and diagnostics
        and any(bool(item.get("cem_used")) for item in diagnostics)
    )
    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_gate_pass": candidate_gate,
        "operationally_accepted": False,
        "reason": (
            "CPU CEM candidate generated; independent exact replay and mesh-convergence promotion are still required"
            if candidate_gate else
            "CPU CEM candidate generation or feasibility gate failed"
        ),
        "profile": str(profile),
        "speed_policy_csv": str(plan_path),
        "simulation_summary_json": str(summary_path),
    }
    manifest_path = output / "CEM_CANDIDATE_ONLY.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if candidate_gate else 2


if __name__ == "__main__":
    raise SystemExit(main())
