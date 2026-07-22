from pathlib import Path

import yaml

import scripts.stage_bwsc2025_time_travel as staging


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "project_packages" / "bwsc2025_time_travel_sils"


def test_bwsc2025_time_travel_project_keeps_authored_blank_inputs():
    for name in (
        "profile.yaml",
        "profile_reference_sils.yaml",
        "profile_reference_sils_smoke.yaml",
        "README.md",
    ):
        assert (PROJECT / name).is_file()

    profile = yaml.safe_load((PROJECT / "profile.yaml").read_text(encoding="utf-8"))
    assert profile["meta"]["name"] == "bwsc2025_time_travel_sils"
    assert profile["live"]["sils_replay"]["auto_start"] is False

    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    assert "### 1." in readme
    assert "### 17." in readme
    assert "実測スロットル開度はありません" in readme


def test_reset_removes_staged_and_generated_files_but_preserves_authored_files(
    monkeypatch, tmp_path: Path
):
    project = tmp_path / "project"
    staged = project / "data" / "route" / "imported.csv"
    authored = project / "data" / "known" / "vehicle_parameters.yaml"
    generated = project / "outputs" / "workflow" / "gate.json"
    reference_map = project / "maps" / "reference_fit" / "map.csv"
    prior_map = project / "maps" / "prior" / "map.csv"
    for path in (staged, authored, generated, reference_map, prior_map):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")

    monkeypatch.setattr(staging, "PROJECT", project)
    monkeypatch.setattr(staging, "GROUPS", {"route": {"source.csv": "data/route/imported.csv"}})
    staging.reset()

    assert authored.is_file()
    assert not staged.exists()
    assert not generated.exists()
    assert not reference_map.exists()
    assert not prior_map.exists()
