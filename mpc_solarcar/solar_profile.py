from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def require_csv_data_rows(
    path: str | Path,
    *,
    label: str,
    required_columns: tuple[str, ...] = (),
) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} CSV was not found: {resolved}")
    with resolved.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = tuple(reader.fieldnames or ())
        missing = [column for column in required_columns if column not in header]
        if missing:
            raise ValueError(f"{label} CSV is missing columns {missing}: {resolved}")
        if next(reader, None) is None:
            raise ValueError(
                f"{label} CSV has a header but no data rows: {resolved}. "
                "Fill the template or select an identified vehicle profile before launch."
            )
    return resolved


def _resolve_profile_path(path_like: str | Path) -> Path:
    raw = Path(str(path_like or "").strip()).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    candidates = [
        (Path.cwd() / raw).resolve(),
        (ROOT / raw).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def resolve_relative_path(base_dir: str | Path, path_like: str | Path) -> str:
    raw = str(path_like or "").strip()
    if not raw:
        return ""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return str(path.resolve())
    base = Path(base_dir).resolve()
    candidate = (base / path).resolve()
    if candidate.exists():
        return str(candidate)
    repo_candidate = (ROOT / path).resolve()
    if repo_candidate.exists():
        return str(repo_candidate)
    return str(candidate)


def load_profile(path_like: str | Path) -> tuple[Path, dict]:
    profile_path = _resolve_profile_path(path_like)
    with profile_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"profile must be a mapping: {profile_path}")
    return profile_path, cfg


def merged_dict(*payloads: dict | None) -> dict:
    def _merge(dst: dict, src: dict) -> dict:
        for key, value in (src or {}).items():
            if isinstance(value, dict) and isinstance(dst.get(key), dict):
                dst[key] = _merge(copy.deepcopy(dst[key]), value)
            else:
                dst[key] = copy.deepcopy(value)
        return dst

    out: dict[str, Any] = {}
    for payload in payloads:
        if isinstance(payload, dict):
            out = _merge(out, payload)
    return out


def get_section(cfg: dict, key: str, default: Any = None) -> Any:
    current: Any = cfg
    for part in str(key or "").split("."):
        if not part:
            continue
        if not isinstance(current, dict):
            return copy.deepcopy(default) if default is not None else {}
        current = current.get(part)
        if current is None:
            return copy.deepcopy(default) if default is not None else {}
    if current is None:
        return copy.deepcopy(default) if default is not None else {}
    return copy.deepcopy(current)


def get_path(cfg: dict, profile_path: str | Path, key: str, default: str = "") -> str:
    profile_dir = Path(profile_path).resolve().parent
    raw = ""
    paths_cfg = cfg.get("paths", {}) if isinstance(cfg, dict) else {}
    if isinstance(paths_cfg, dict):
        raw = str(paths_cfg.get(key, "") or "").strip()
    if not raw:
        raw = str(get_section(cfg, key, default) or "").strip()
    if not raw:
        raw = str(default or "").strip()
    return resolve_relative_path(profile_dir, raw)


def ensure_live_release_allowed(cfg: dict, profile_path: str | Path = "") -> None:
    """Reject blocked profiles and verify battery evidence behind an explicit release."""
    meta = get_section(cfg, "meta")
    if not isinstance(meta, dict):
        return
    production_allowed = meta.get("production_live_allowed")
    if production_allowed is True:
        _ensure_production_battery_evidence(cfg, profile_path)
        return
    if production_allowed is not False:
        return
    release_status = str(meta.get("release_status", "unspecified") or "unspecified")
    profile_label = str(profile_path or "<unknown profile>")
    raise RuntimeError(
        "Live startup blocked by profile safety gate: "
        f"production_live_allowed=false, release_status={release_status}, "
        f"profile={profile_label}"
    )


def _ensure_production_battery_evidence(cfg: dict, profile_path: str | Path) -> None:
    """Require independently identified 1-RC assets before live release."""
    profile = Path(profile_path).expanduser().resolve() if str(profile_path or "").strip() else ROOT
    profile_dir = profile.parent if profile.suffix else profile
    identification = get_section(cfg, "identification")
    battery_ecm = get_section(identification, "battery_ecm")
    required_refs = ("summary_json", "ocv_csv", "r0_total_csv", "r1_csv", "tau_csv")
    missing_refs = [key for key in required_refs if not str(battery_ecm.get(key, "") or "").strip()]
    runtime_paths = get_section(cfg, "paths")
    missing_runtime = [
        key for key in ("ocv_soc_map", "rint_map", "r1_map", "tau_map")
        if not str(runtime_paths.get(key, "") or "").strip()
    ]
    if missing_refs or missing_runtime:
        raise RuntimeError(
            "Live startup blocked by battery evidence gate: "
            f"missing identification refs={missing_refs}, runtime maps={missing_runtime}"
        )

    missing_files = []
    for namespace, refs, keys in (
        ("identification", battery_ecm, required_refs[1:]),
        ("runtime", runtime_paths, ("ocv_soc_map", "rint_map", "r1_map", "tau_map")),
    ):
        for key in keys:
            raw = Path(str(refs[key])).expanduser()
            resolved = raw if raw.is_absolute() else (profile_dir / raw).resolve()
            if not resolved.is_file():
                missing_files.append(f"{namespace}.{key}={resolved}")
    if missing_files:
        raise RuntimeError(
            "Live startup blocked by battery evidence gate: missing map files="
            + ", ".join(missing_files)
        )

    def resolve_evidence_path(refs: dict, key: str) -> Path:
        raw = Path(str(refs[key])).expanduser()
        return raw if raw.is_absolute() else (profile_dir / raw).resolve()

    map_pairs = (
        ("ocv_soc_map", "ocv_csv"),
        ("rint_map", "r0_total_csv"),
        ("r1_map", "r1_csv"),
        ("tau_map", "tau_csv"),
    )
    mismatched_maps = []
    for runtime_key, evidence_key in map_pairs:
        runtime_path = resolve_evidence_path(runtime_paths, runtime_key)
        evidence_path = resolve_evidence_path(battery_ecm, evidence_key)
        runtime_digest = hashlib.sha256(runtime_path.read_bytes()).hexdigest()
        evidence_digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        if runtime_digest != evidence_digest:
            mismatched_maps.append(
                f"paths.{runtime_key} does not match identification.battery_ecm.{evidence_key}"
            )
    if mismatched_maps:
        raise RuntimeError(
            "Live startup blocked by battery evidence gate: runtime maps are not the "
            "independently accepted identification outputs: " + ", ".join(mismatched_maps)
        )

    raw_summary = Path(str(battery_ecm["summary_json"])).expanduser()
    summary_path = raw_summary if raw_summary.is_absolute() else (profile_dir / raw_summary).resolve()
    if not summary_path.is_file():
        raise RuntimeError(
            f"Live startup blocked by battery evidence gate: summary not found: {summary_path}"
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Live startup blocked by battery evidence gate: invalid summary {summary_path}: {exc}"
        ) from exc
    forbidden = {
        "gate_pass": summary.get("gate_pass") is not True,
        "fixed_cell_resistance_prior_used": summary.get("fixed_cell_resistance_prior_used") is not False,
        "loaded_voltage_slope_used_as_r0": summary.get("loaded_voltage_slope_used_as_r0") is not False,
    }
    failed = [key for key, is_failed in forbidden.items() if is_failed]
    if failed:
        raise RuntimeError(
            "Live startup blocked by battery evidence gate: "
            f"failed summary claims={failed}, summary={summary_path}"
        )
    model = get_section(cfg, "model")
    required_min = float(model.get("soc_min", 0.05))
    required_max = float(model.get("soc_max", 0.95))
    identified_range = summary.get("operational_soc_range", [])
    if not isinstance(identified_range, list) or len(identified_range) != 2:
        raise RuntimeError(
            "Live startup blocked by battery evidence gate: operational_soc_range is missing"
        )
    identified_min, identified_max = (float(identified_range[0]), float(identified_range[1]))
    if identified_min > required_min + 1.0e-12 or identified_max < required_max - 1.0e-12:
        raise RuntimeError(
            "Live startup blocked by battery evidence gate: identified SoC range "
            f"[{identified_min}, {identified_max}] does not cover runtime "
            f"[{required_min}, {required_max}]"
        )
