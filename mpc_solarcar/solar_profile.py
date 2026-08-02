from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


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
    """Reject live startup when a profile explicitly blocks production use."""
    meta = get_section(cfg, "meta")
    if not isinstance(meta, dict) or meta.get("production_live_allowed") is not False:
        return
    release_status = str(meta.get("release_status", "unspecified") or "unspecified")
    profile_label = str(profile_path or "<unknown profile>")
    raise RuntimeError(
        "Live startup blocked by profile safety gate: "
        f"production_live_allowed=false, release_status={release_status}, "
        f"profile={profile_label}"
    )

