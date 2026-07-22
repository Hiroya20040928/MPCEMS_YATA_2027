from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "exports" / f"solarcar_only_package_{datetime.now().strftime('%Y%m%d')}"

TOP_LEVEL_FILES = [
    ".gitignore",
    "Install-SolarSim.ps1",
    "README.md",
    "SolarSim.ps1",
    "Tutorial.ps1",
    "package.xml",
    "pytest.ini",
    "requirements-dev.txt",
    "setup.cfg",
    "setup.py",
]

TOP_LEVEL_DIRS = [
    "config",
    "dashboard",
    "inputs",
    "launch",
    "maps",
    "mpc_solarcar",
    "resource",
    "scripts",
    "templates",
    "tests",
    "tutorial",
]

DOC_DIRS = [
    "docs/solar_all_in_one_manual",
    "docs/flow_workbook",
    "docs/complete_flow_workbook",
    "docs/mle_hand_calculation_workbook",
    "docs/deployment_operation_manual",
    "docs/package_inventory",
    "docs/tutorial",
    "docs/operations",
]

PROJECT_PACKAGES = [
    "bwsc2027_template",
    "other_template",
    "bwsc2025_fitted_mle13_grounded_segmented",
    "bwsc2025_time_travel_sils",
]

CURRENT_FITTED_PACKAGE = "bwsc2025_fitted_mle13_grounded_segmented"
CURRENT_FITTED_KEEP_PROFILES = {
    "profile.yaml",
    "profile_mle15_dcir_uncertain_terminal.yaml",
    "profile_mle15_fastest_certified.yaml",
}
CURRENT_FITTED_KEEP_OUTPUT_DIRS = {
    "identification",
    "profile_mle15_fastest_certified",
    "reports",
}
CURRENT_FITTED_KEEP_IDENTIFICATION_DIRS = {
    "runs",
}
CURRENT_FITTED_KEEP_REPORT_PREFIXES = (
    "profile_mle15_fastest_certified_fit_fullsim_report",
    "current_maps_and_coefficients",
)
CURRENT_FITTED_REQUIRED_PATHS = (
    "profile.yaml",
    "profile_mle15_dcir_uncertain_terminal.yaml",
    "profile_mle15_fastest_certified.yaml",
    "outputs/identification/runs/mle15_dcir_uncertain_terminal/bwsc2025_fitted_mle13_grounded_segmented_generic_fit_summary.yaml",
    "outputs/profile_mle15_fastest_certified/latest_simulation_run.json",
    "outputs/reports/current_maps_and_coefficients.md",
    "outputs/reports/profile_mle15_fastest_certified_fit_fullsim_report_model_acceptance.yaml",
    "outputs/reports/profile_mle15_fastest_certified_fit_fullsim_report.pdf",
)

REMOVE_FILES = [
    "passo_run.sh",
    "launch/passo_autostart.launch.py",
    "launch/passo_live.launch.py",
    "mpc_solarcar/magnet_field_viewer.py",
    "mpc_solarcar/preflight_node.py",
    "mpc_solarcar/logger_node.py",
    "mpc_solarcar/can_obd_node.py",
    "mpc_solarcar/config_wizard_node.py",
    "mpc_solarcar/throttle_advisory_node.py",
    "mpc_solarcar/panel_node.py",
    "scripts/obd_scan.py",
    "scripts/postprocess_fuel.py",
    "scripts/reevaluate_fourier_gpu_candidates.py",
    "docs/solar_all_in_one_manual/solar_all_in_one_manual.aux",
    "docs/solar_all_in_one_manual/solar_all_in_one_manual.log",
    "docs/solar_all_in_one_manual/solar_all_in_one_manual.out",
    "docs/solar_all_in_one_manual/solar_all_in_one_manual.toc",
    "docs/solar_all_in_one_manual/dashboard_demo.png",
    "docs/solar_all_in_one_manual/dashboard_demo_1920.png",
]

REMOVE_DIRS = [
    "dashboard_magnetic_coupler",
    "inputs/external_docs",
    "docs/solar_all_in_one_manual/preview_pages",
    "docs/solar_all_in_one_manual/preview_pages_fitz",
    "docs/flow_workbook/preview_pages",
    "docs/flow_workbook/qa_all",
    "docs/complete_flow_workbook/preview",
]

REMOVE_PATTERNS = [
    re.compile(r"(^|[/\\])magnetic_"),
    re.compile(r"(^|[/\\])[^/\\]*magnetic[^/\\]*", re.IGNORECASE),
    re.compile(r"(^|[/\\])find_existing_magnetic_coupler_solution\.py$"),
    re.compile(r"(^|[/\\])generate_bachelor_thesis_magnetic_coupler\.py$"),
    re.compile(r"(^|[/\\])generate_freearray_"),
    re.compile(r"(^|[/\\])generate_magnetic_coupler_"),
    re.compile(r"(^|[/\\])run_global_magnetic_coupler_campaign\.py$"),
    re.compile(r"(^|[/\\])run_magnetic_coupler_"),
    re.compile(r"(^|[/\\])run_freearray_"),
    re.compile(r"(^|[/\\])run_linear_restore_"),
    re.compile(r"(^|[/\\])run_structured_root_redesign_search\.py$"),
    re.compile(r"(^|[/\\])build_linear_restore_derivation_report\.py$"),
    re.compile(r"(^|[/\\])continue_freearray_"),
    re.compile(r"(^|[/\\])continue_linear_restore_"),
    re.compile(r"(^|[/\\])render_mujoco_"),
    re.compile(r"(^|[/\\])render_corridor_schematic_video\.py$"),
    re.compile(r"(^|[/\\])[^/\\]+\.(aux|log|out|toc)$"),
    re.compile(r"(^|[/\\])(?:build_date_pass\d+|[^/\\]+\.(?:build|pass)\d+|[^/\\]+\.tex\.build)\.txt$"),
    re.compile(r"^docs/.+updated_.+\.png$"),
    re.compile(r"(^|[/\\])qa_.+\.png$"),
]


def copy_path(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def safe_rmtree(path: Path) -> None:
    def _onerror(func, target, exc_info):
        os.chmod(target, 0o666)
        func(target)

    shutil.rmtree(path, onerror=_onerror)


def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def should_remove(path: Path, root: Path) -> bool:
    relpath = rel(path, root)
    if relpath in {p.replace("\\", "/") for p in REMOVE_FILES}:
        return True
    return any(pattern.search(relpath) for pattern in REMOVE_PATTERNS)


def prune_paths(dst_root: Path) -> list[str]:
    removed: list[str] = []

    cache_dirs = [
        path
        for path in dst_root.rglob("*")
        if path.is_dir() and path.name in {"__pycache__", ".pytest_cache"}
    ]
    for path in sorted(cache_dirs, key=lambda item: len(item.parts), reverse=True):
        safe_rmtree(path)
        removed.append(rel(path, dst_root))

    for raw in REMOVE_DIRS:
        target = dst_root / raw
        if target.exists():
            safe_rmtree(target)
            removed.append(raw.replace("\\", "/"))

    for raw in REMOVE_FILES:
        target = dst_root / raw
        if target.exists():
            target.unlink()
            removed.append(raw.replace("\\", "/"))

    candidates = sorted(
        [path for path in dst_root.rglob("*") if path.is_file()],
        key=lambda item: len(item.parts),
        reverse=True,
    )
    for path in candidates:
        if should_remove(path, dst_root):
            path.unlink()
            removed.append(rel(path, dst_root))

    for path in sorted([p for p in dst_root.rglob("*") if p.is_dir()], key=lambda item: len(item.parts), reverse=True):
        try:
            next(path.iterdir())
        except StopIteration:
            safe_rmtree(path)

    return sorted(set(removed))


def prune_current_fitted_history(dst_root: Path) -> list[str]:
    """Keep only the MLE15 operational model and its certification evidence."""
    removed: list[str] = []
    pkg_root = dst_root / "project_packages" / CURRENT_FITTED_PACKAGE
    if not pkg_root.exists():
        return removed

    for profile in sorted(pkg_root.glob("profile*.yaml")):
        if profile.name not in CURRENT_FITTED_KEEP_PROFILES:
            profile.unlink()
            removed.append(rel(profile, dst_root))

    outputs_root = pkg_root / "outputs"
    if outputs_root.exists():
        for child in sorted(outputs_root.iterdir()):
            if child.is_dir() and child.name not in CURRENT_FITTED_KEEP_OUTPUT_DIRS:
                safe_rmtree(child)
                removed.append(rel(child, dst_root))
            elif child.is_file():
                child.unlink()
                removed.append(rel(child, dst_root))

    identification_root = outputs_root / "identification"
    if identification_root.exists():
        for child in sorted(identification_root.iterdir()):
            if child.is_dir() and child.name not in CURRENT_FITTED_KEEP_IDENTIFICATION_DIRS:
                safe_rmtree(child)
                removed.append(rel(child, dst_root))
            elif child.is_file():
                child.unlink()
                removed.append(rel(child, dst_root))

        runs_root = identification_root / "runs"
        if runs_root.exists():
            for run in sorted(runs_root.iterdir()):
                if run.name != "mle15_dcir_uncertain_terminal":
                    if run.is_dir():
                        safe_rmtree(run)
                    else:
                        run.unlink()
                    removed.append(rel(run, dst_root))

    reports_root = outputs_root / "reports"
    if reports_root.exists():
        for report in sorted(reports_root.iterdir()):
            if not report.name.startswith(CURRENT_FITTED_KEEP_REPORT_PREFIXES):
                if report.is_dir():
                    safe_rmtree(report)
                else:
                    report.unlink()
                removed.append(rel(report, dst_root))

    for path in sorted([p for p in pkg_root.rglob("*") if p.is_dir()], key=lambda item: len(item.parts), reverse=True):
        try:
            next(path.iterdir())
        except StopIteration:
            safe_rmtree(path)

    return sorted(set(removed))


def prune_self_learning_history(dst_root: Path) -> list[str]:
    root = dst_root / "project_packages" / CURRENT_FITTED_PACKAGE / "outputs" / "self_learning_upper"
    if not root.exists():
        return []
    removed: list[str] = []
    completed = sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "self_learning_upper_planner_summary.json").is_file()
    )
    keep = completed[-1] if completed else None
    for path in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda item: item.name):
        if keep is not None and path == keep:
            candidates = path / "candidates"
            if candidates.exists():
                safe_rmtree(candidates)
                removed.append(rel(candidates, dst_root))
            continue
        safe_rmtree(path)
        removed.append(rel(path, dst_root))
    return removed


def _resolve_source_document(dst_root: Path, raw: str) -> Path | None:
    candidate = Path(raw)
    candidates = [candidate] if candidate.is_absolute() else [dst_root / candidate, ROOT / candidate]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def _bundle_yaml_source_fields(
    payload: object,
    *,
    dst_root: Path,
    package_root: Path,
    bundle_dir: Path,
    key_path: tuple[str, ...] = (),
) -> list[str]:
    bundled: list[str] = []
    if isinstance(payload, dict):
        for key, value in list(payload.items()):
            path = key_path + (str(key),)
            if str(key).startswith("source_") and isinstance(value, str):
                source = _resolve_source_document(dst_root, value)
                if source is None:
                    continue
                prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(path))
                destination = bundle_dir / f"{prefix}__{source.name}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                payload[key] = destination.relative_to(package_root).as_posix()
                bundled.append(destination.relative_to(dst_root).as_posix())
            else:
                bundled.extend(
                    _bundle_yaml_source_fields(
                        value,
                        dst_root=dst_root,
                        package_root=package_root,
                        bundle_dir=bundle_dir,
                        key_path=path,
                    )
                )
    elif isinstance(payload, list):
        for index, value in enumerate(list(payload)):
            if key_path and key_path[-1] == "source_documents" and isinstance(value, str):
                source = _resolve_source_document(dst_root, value)
                if source is None:
                    continue
                destination = bundle_dir / f"terminal_source_{index:02d}__{source.name}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                payload[index] = destination.relative_to(package_root).as_posix()
                bundled.append(destination.relative_to(dst_root).as_posix())
            else:
                bundled.extend(
                    _bundle_yaml_source_fields(
                        value,
                        dst_root=dst_root,
                        package_root=package_root,
                        bundle_dir=bundle_dir,
                        key_path=key_path + (str(index),),
                    )
                )
    return bundled


def bundle_current_fitted_evidence(dst_root: Path) -> list[str]:
    package_root = dst_root / "project_packages" / CURRENT_FITTED_PACKAGE
    bundle_dir = package_root / "data" / "identification" / "evidence" / "source_documents"
    bundled: list[str] = []
    source_yamls = sorted(package_root.rglob("grounded_map_sources.yaml"))
    terminal_yaml = package_root / "data" / "identification" / "evidence" / "terminal_anchor.yaml"
    if terminal_yaml.exists():
        source_yamls.append(terminal_yaml)

    for yaml_path in source_yamls:
        payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        bundled.extend(
            _bundle_yaml_source_fields(
                payload,
                dst_root=dst_root,
                package_root=package_root,
                bundle_dir=bundle_dir,
            )
        )
        yaml_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
            newline="\n",
        )
    return sorted(set(bundled))


def _declared_source_values(payload: object, key_path: tuple[str, ...] = ()):
    if isinstance(payload, dict):
        for key, value in payload.items():
            path = key_path + (str(key),)
            if str(key).startswith("source_") and isinstance(value, str):
                yield ".".join(path), value
            else:
                yield from _declared_source_values(value, path)
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            path = key_path + (str(index),)
            if key_path and key_path[-1] == "source_documents" and isinstance(value, str):
                yield ".".join(path), value
            else:
                yield from _declared_source_values(value, path)


def validate_current_fitted_release(dst_root: Path) -> None:
    pkg_root = dst_root / "project_packages" / CURRENT_FITTED_PACKAGE
    missing = [raw for raw in CURRENT_FITTED_REQUIRED_PATHS if not (pkg_root / raw).is_file()]
    if missing:
        joined = "\n  - ".join(missing)
        raise RuntimeError(f"MLE15 release evidence is incomplete:\n  - {joined}")

    manifest_path = pkg_root / "outputs" / "profile_mle15_fastest_certified" / "latest_simulation_run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("adoption_gate_pass") is not True:
        raise RuntimeError(
            "The MLE15 full-course result did not pass the prediction/execution, "
            "terminal-SoC, solver, and exhaustive-library adoption gate."
        )

    missing_references = []
    for profile_name in sorted(CURRENT_FITTED_KEEP_PROFILES):
        profile_path = pkg_root / profile_name
        profile = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
        referenced = profile.get("paths", {}) or {}
        for key, raw in sorted(referenced.items()):
            if not isinstance(raw, str) or not raw.strip():
                continue
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = pkg_root / candidate
            if not candidate.is_file():
                missing_references.append(f"{profile_name}:paths.{key}={raw}")
    if missing_references:
        joined = "\n  - ".join(missing_references)
        raise RuntimeError(f"MLE15 profile contains unresolved data/map paths:\n  - {joined}")

    unresolved_evidence = []
    evidence_yamls = sorted(pkg_root.rglob("grounded_map_sources.yaml"))
    terminal_yaml = pkg_root / "data" / "identification" / "evidence" / "terminal_anchor.yaml"
    if terminal_yaml.exists():
        evidence_yamls.append(terminal_yaml)
    for evidence_yaml in evidence_yamls:
        payload = yaml.safe_load(evidence_yaml.read_text(encoding="utf-8")) or {}
        for key, raw in _declared_source_values(payload):
            path = Path(raw)
            if path.is_absolute() or not (pkg_root / path).is_file():
                unresolved_evidence.append(
                    f"{evidence_yaml.relative_to(pkg_root).as_posix()}:{key}={raw}"
                )
    if unresolved_evidence:
        joined = "\n  - ".join(unresolved_evidence)
        raise RuntimeError(f"MLE15 evidence is not self-contained:\n  - {joined}")


def patch_setup_py(dst_root: Path) -> None:
    path = dst_root / "setup.py"
    text = path.read_text(encoding="utf-8")
    filtered_lines = []
    blocked = (
        "magnetic_coupler",
        "magnet_field_viewer",
        '"python-can"',
        '"can_obd_node =',
        '"preflight_node =',
        '"logger_node =',
        '"config_wizard_node =',
        '"throttle_advisory_node =',
        '"panel_node =',
    )
    for line in text.splitlines():
        if any(token in line for token in blocked):
            continue
        filtered_lines.append(line)
    path.write_text("\n".join(filtered_lines) + "\n", encoding="utf-8")

    package_xml = dst_root / "package.xml"
    xml_text = package_xml.read_text(encoding="utf-8")
    xml_text = xml_text.replace("  <exec_depend>python3-can</exec_depend>\n", "")
    package_xml.write_text(xml_text, encoding="utf-8")


def patch_mpc_node(dst_root: Path) -> None:
    path = dst_root / "mpc_solarcar" / "mpc_node.py"
    text = path.read_text(encoding="utf-8")

    text = text.replace(
        """    \"\"\"\n    MPC node with two modes:\n      - Default: solarcar MPC (forecast-driven)\n      - Passo mode: fuel-minimizing advisory MPC\n    \"\"\"\n""",
        '    """Forecast-driven solarcar MPC node."""\n',
        1,
    )
    mode_dispatch = """        self.declare_parameter('passo_mode', False)\n        self.passo_mode = bool(self.get_parameter('passo_mode').value)\n        if self.passo_mode:\n            self._init_passo()\n        else:\n            self._init_solar()\n"""
    if mode_dispatch in text:
        text = text.replace(mode_dispatch, "        self._init_solar()\n", 1)
    elif "        self._init_solar()\n" not in text or "passo_mode" in text:
        raise RuntimeError("MPC mode dispatch block was not found while creating the solar-only package")

    marker = "    # -------------------- passo mode --------------------\n"
    main_marker = "\ndef main():\n"
    if marker in text and main_marker in text:
        start = text.index(marker)
        end = text.index(main_marker)
        text = text[:start].rstrip() + "\n\n" + text[end + 1 :]

    path.write_text(text, encoding="utf-8")


def write_readme(dst_root: Path, removed: list[str]) -> None:
    readme = dst_root / "README_SOLAR_ONLY.md"
    lines = [
        "# ソーラーカー専用パッケージ",
        "",
        "PASSO・燃料計・磁気カプラ系を除外し、ソーラーカーEMSの同定、事前シミュレーション、ROS 2ライブ運用、記録、表示だけを残した配布版です。",
        "",
        "## 最初に読むもの",
        "- 全モード・構造・数式: `docs/solar_all_in_one_manual/solar_all_in_one_manual.pdf`",
        "- Windows/Ubuntu導入と運用手順: `docs/deployment_operation_manual/solar_mpc_deployment_operation_manual.pdf`",
        "- MPC手計算問題・解答用紙・解答: `docs/complete_flow_workbook/`",
        "- MLE手計算問題・解答用紙・解答: `docs/mle_hand_calculation_workbook/`",
        "- 全ファイル一覧と役割: `docs/package_inventory/package_source_inventory.md`",
        "- 合成データ操作チュートリアル: `docs/tutorial/solar_mpc_tutorial_ja.pdf`",
        "",
        "## 未昇格機能",
        "- MLE35以降、GPU速度計画探索、mesh convergence、GPU acceptanceの実装は含めません。",
        "- `config/release_feature_status.yaml` に列挙した安全停止型ダミーが通常実行で終了コード2を返します。",
        "- `--tutorial` で作る契約成果物は `operational: false` であり、本番採用できません。",
        "",
        "## MLE15研究再現入口（本番未承認）",
        "- 既定の本番入口ではありません。独立モデル検証ゲートが未合格のため、live運用へ指定しないでください。",
        "- 研究再現用入口: `project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile.yaml`",
        "- 再同定比較用: `project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_dcir_uncertain_terminal.yaml`",
        "- 3026.9 km有限候補集合の研究用: `project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml`",
        "- 統合報告書: `project_packages/bwsc2025_fitted_mle13_grounded_segmented/outputs/reports/profile_mle15_fastest_certified_fit_fullsim_report.pdf`",
        "- 注意: 2831 kmの終端SoCは複数の観測チャネルをランダム効果モデルで統合しています。同期済みBMS coulomb countがない限り、狭い誤差幅を断定せず、報告書の95%区間を運用上の不確かさとして扱ってください。",
        "",
        "## 基本コマンド",
        "- 同定: `python scripts/run_vehicle_identification.py --profile project_packages/<vehicle>/profile.yaml`",
        "- 事前シミュレーション: `powershell -ExecutionPolicy Bypass -File .\\SolarSim.ps1 -Action simulate -Profile project_packages/<vehicle>/profile.yaml`",
        "- Wi-Fiライブ: `powershell -ExecutionPolicy Bypass -File .\\SolarSim.ps1 -Mode live_wifi -Action up -Profile project_packages/<vehicle>/profile.yaml`",
        "- 監査: `python scripts/audit_solar_package.py`",
        "- テスト: `python -m pytest -q`",
        "- 教材: `.\\Tutorial.ps1 -Action init`、`.\\Tutorial.ps1 -Action run-all`、`.\\Tutorial.ps1 -Action reset`",
        "",
        "## 同梱範囲",
        "- 上位/下位MPC、offline simulation、live/live_wifi、logger、dashboard、同定パイプライン、空テンプレート、全資料を含みます。",
        "- `bwsc2027_template` と `other_template` は入力用の空プロジェクトです。",
        "",
        "## 元ワークスペースから除外したもの",
        "- PASSO、燃料計、磁気カプラ、旧世代の同定パッケージ、build/install/log、一時成果物、巨大な原資料アーカイブを除外しています。",
        "",
        "## 除外パス一覧",
    ]
    lines.extend(f"- `{item}`" for item in removed)
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(dst_root: Path, removed: list[str], copied: list[str]) -> None:
    payload = {
        "generated_at": datetime.now().isoformat(),
        "source_root": "repository-export-source",
        "output_root": ".",
        "copied_items": copied,
        "removed_items": removed,
        "project_packages": PROJECT_PACKAGES,
    }
    (dst_root / "solarcar_only_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def refresh_quality_artifacts(dst_root: Path) -> None:
    commands = (
        [sys.executable, "scripts/generate_package_inventory.py"],
        [sys.executable, "scripts/audit_solar_package.py"],
    )
    for command in commands:
        subprocess.run(command, cwd=dst_root, check=True)


def build_clean_copy(output_dir: Path, force: bool) -> Path:
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"{output_dir} already exists. Use --force to replace it.")
        safe_rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for raw in TOP_LEVEL_FILES:
        src = ROOT / raw
        if src.exists():
            copy_path(src, output_dir / raw)
            copied.append(raw)
    for raw in TOP_LEVEL_DIRS:
        src = ROOT / raw
        if src.exists():
            copy_path(src, output_dir / raw)
            copied.append(raw)
    for raw in DOC_DIRS:
        src = ROOT / raw
        if src.exists():
            copy_path(src, output_dir / raw)
            copied.append(raw)

    project_root = output_dir / "project_packages"
    project_root.mkdir(parents=True, exist_ok=True)
    for name in PROJECT_PACKAGES:
        src = ROOT / "project_packages" / name
        if src.exists():
            copy_path(src, project_root / name)
            copied.append(f"project_packages/{name}")

    removed = prune_paths(output_dir)
    removed.extend(prune_current_fitted_history(output_dir))
    removed.extend(prune_self_learning_history(output_dir))
    copied.extend(bundle_current_fitted_evidence(output_dir))
    validate_current_fitted_release(output_dir)
    patch_setup_py(output_dir)
    patch_mpc_node(output_dir)
    write_readme(output_dir, removed)
    write_manifest(output_dir, removed, copied)
    refresh_quality_artifacts(output_dir)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a solar-car-only distribution copy.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Replace the output directory if it already exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = build_clean_copy(args.output_dir.resolve(), force=args.force)
    print(output_dir)


if __name__ == "__main__":
    main()
