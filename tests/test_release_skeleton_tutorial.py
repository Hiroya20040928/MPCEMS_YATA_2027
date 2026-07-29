from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import tutorial_mode


def test_release_feature_ledger_paths_exist():
    payload = yaml.safe_load((ROOT / "config" / "release_feature_status.yaml").read_text(encoding="utf-8"))
    assert payload["release_policy"] == "operational_code_only"
    placeholders = payload["placeholders"]
    assert len(placeholders) >= 20
    missing = [item["path"] for item in placeholders if not (ROOT / item["path"]).is_file()]
    assert missing == []


def test_unreleased_python_feature_fails_closed(tmp_path):
    script = ROOT / "scripts" / "gpu_upper_policy_search.py"
    blocked = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert blocked.returncode == 2
    blocked_payload = json.loads(blocked.stdout)
    assert blocked_payload["operational"] is False
    assert blocked_payload["adoption_allowed"] is False

    output = tmp_path / "contract.json"
    tutorial = subprocess.run(
        [sys.executable, str(script), "--tutorial", "--output", str(output)],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert tutorial.returncode == 0
    tutorial_payload = json.loads(output.read_text(encoding="utf-8"))
    assert tutorial_payload["tutorial_mode"] is True
    assert tutorial_payload["operational"] is False


def test_tutorial_runs_all_stages_and_resets(monkeypatch, tmp_path):
    work = tmp_path / "project_packages" / "tutorial_work"
    output = tmp_path / "outputs" / "tutorial"
    monkeypatch.setattr(tutorial_mode, "WORK_PROJECT", work)
    monkeypatch.setattr(tutorial_mode, "OUTPUT_ROOT", output)
    monkeypatch.setattr(tutorial_mode, "CLEANUP_ROOT", tmp_path)

    tutorial_mode.initialize()
    results = {
        name: tutorial_mode.STAGE_FUNCTIONS[name]() for name in tutorial_mode.STAGES
    }
    assert results["inventory"]["pass"] is True
    assert results["weather"]["coverage_pass"] is True
    assert results["simulate"]["finish_reached"] is True
    assert results["simulate"]["adoption_gate_pass"] is False
    assert results["preflight"]["tutorial_pass"] is True
    assert results["preflight"]["operational_adoption_pass"] is False
    assert results["live-dry-run"]["network_transmission_performed"] is False

    state = tutorial_mode.status()
    assert all(state["stages"].values())
    reset = tutorial_mode.reset()
    assert reset["blank_templates_preserved"] is True
    assert not work.exists()
    assert not output.exists()
    assert tutorial_mode.ASSET_PROJECT.is_dir()
