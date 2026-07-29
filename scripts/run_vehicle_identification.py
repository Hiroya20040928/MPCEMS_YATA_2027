#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]
for candidate in (SCRIPT_DIR, ROOT):
    raw = os.fspath(candidate)
    if raw not in sys.path:
        sys.path.insert(0, raw)

from build_bwsc2025_fitted_package import (
    BATTERY_NOMINAL_VOLTAGE_V,
    INVALID_PACK_VOLTAGE_MIN_V,
    ROOT,
    TIMEZONE_LOCAL,
    BatteryFitResult,
    MotionFitResult,
    PostRefineResult,
    PvFitResult,
    attach_archive_pv_model,
    build_grounded_map_assets,
    build_stage_anchors,
    build_model_from_map_assets,
    build_model_from_profile_cfg,
    compile_tex,
    dcir_observations,
    ensure_dir,
    fit_battery_parameters,
    fit_map_shapes,
    fit_motion_parameters,
    fit_pv_parameters,
    infer_soc_from_loaded_state,
    joint_refine_parameters,
    joint_replay,
    load_profile_yaml,
    metrics_from_replay,
    post_refine_replay_scalars,
    replay_segment_start_mask,
    resample_for_fit,
    soc_fit_upper_bound,
    write_current_maps_and_coefficients,
    write_scaled_maps,
)


FIT_QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "quick": {
        "battery_restart_count": 2,
        "battery_maxiter": 50,
        "motion_restart_count": 3,
        "motion_maxiter": 70,
        "joint_restart_count": 2,
        "joint_random_start_count": 8,
        "joint_local_topk": 2,
        "joint_maxiter": 24,
        "fit_stride": 3,
        "allow_map_shape_fit": False,
        "post_refine_enabled": False,
    },
    "standard": {
        "battery_restart_count": 4,
        "battery_maxiter": 80,
        "motion_restart_count": 5,
        "motion_maxiter": 100,
        "joint_restart_count": 4,
        "joint_random_start_count": 6,
        "joint_local_topk": 3,
        "joint_maxiter": 40,
        "fit_stride": 2,
        "allow_map_shape_fit": True,
        "post_refine_enabled": False,
    },
    "full": {
        "battery_restart_count": 6,
        "battery_maxiter": 140,
        "motion_restart_count": 8,
        "motion_maxiter": 180,
        "joint_restart_count": 6,
        "joint_random_start_count": 18,
        "joint_local_topk": 6,
        "joint_maxiter": 80,
        "fit_stride": 2,
        "allow_map_shape_fit": True,
        "post_refine_enabled": False,
    },
    "ultra": {
        "battery_restart_count": 8,
        "battery_maxiter": 220,
        "motion_restart_count": 10,
        "motion_maxiter": 260,
        "joint_restart_count": 8,
        "joint_random_start_count": 28,
        "joint_local_topk": 8,
        "joint_maxiter": 120,
        "fit_stride": 1,
        "allow_map_shape_fit": True,
        "post_refine_enabled": True,
    },
}


def neutralize_identification_scalars(model):
    """Fit each calibration factor once on top of the declared physical maps."""
    model.p.panel_gain = 1.0
    model.p.drive_eff_scale = 1.0
    model.p.regen_eff_scale = 1.0
    model.p.rint_scale = 1.0
    model.p.r_polarization_ohm = 0.0
    model.aux_power_override_w = None
    return model


def resolve_relative(base_dir: Path, raw: str) -> Path:
    path = Path(str(raw or "").strip())
    if not path:
        return base_dir
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def stage(message: str) -> None:
    print(f"[generic-id] {message}", flush=True)


def load_manifest(package_dir: Path, manifest_arg: str | None) -> Tuple[Path, dict]:
    default_path = package_dir / "data" / "identification" / "identification_manifest.yaml"
    manifest_path = resolve_relative(package_dir, manifest_arg) if manifest_arg else default_path
    with manifest_path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    return manifest_path, payload


def relpath_from(base_dir: Path, target: Path | None) -> str:
    if target is None:
        return ""
    try:
        return os.path.relpath(target, base_dir).replace("\\", "/")
    except Exception:
        return os.fspath(target)


def load_yaml_if_exists(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _terminal_anchor_from_payload(payload: dict) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    anchor = payload.get("terminal_anchor", payload)
    if not isinstance(anchor, dict):
        return {}
    out: Dict[str, Any] = {}
    for key in (
        "count",
        "s_km",
        "voltage_v",
        "current_a",
        "temp_c",
        "soc_target",
        "soc_sigma",
        "soc_evidence_min",
        "soc_evidence_max",
        "voltage_sigma_v",
    ):
        raw = anchor.get(key, None)
        if raw in (None, ""):
            continue
        try:
            out[key] = float(raw)
        except Exception:
            pass
    raw_time = str(anchor.get("time_utc", "") or "").strip()
    if raw_time:
        out["time_utc"] = raw_time
    for key in ("notes", "source_documents", "method", "soc_target_basis"):
        if key in anchor:
            out[key] = anchor[key]
    return out


def _append_reason_column(frame: pd.DataFrame, mask: pd.Series, reason: str) -> None:
    if not mask.any():
        return
    current = frame.loc[mask, "exclude_reason"].fillna("").astype(str)
    merged = np.where(current.str.len() > 0, current + ";" + reason, reason)
    frame.loc[mask, "exclude_reason"] = merged


def resolve_manifest_context(package_dir: Path, manifest: dict) -> dict:
    inputs = manifest.get("inputs", {}) if isinstance(manifest, dict) else {}
    options = manifest.get("options", {}) if isinstance(manifest, dict) else {}
    grounded = manifest.get("grounded_sources", {}) if isinstance(manifest, dict) else {}
    evidence = manifest.get("evidence", {}) if isinstance(manifest, dict) else {}

    def opt_path(raw_value) -> Path | None:
        raw = str(raw_value or "").strip()
        if not raw:
            return None
        return resolve_relative(package_dir, raw)

    actual_event_path = opt_path(inputs.get("actual_event_yaml"))
    counterfactual_event_path = opt_path(inputs.get("counterfactual_event_yaml"))
    terminal_anchor_path = opt_path(inputs.get("terminal_anchor_yaml"))
    grounded_summary_path = opt_path(grounded.get("grounded_map_summary_yaml", "") or options.get("grounded_map_summary_yaml", ""))
    source_inventory_path = opt_path(evidence.get("source_inventory_json"))
    notes_markdown_path = opt_path(evidence.get("notes_markdown"))

    path_key_map = {
        "drive_eff_map": "drive_eff_map_csv",
        "drive_map_eco": "drive_map_eco_csv",
        "drive_map_power": "drive_map_power_csv",
        "regen_eff_map": "regen_eff_map_csv",
        "regen_map_eco": "regen_map_eco_csv",
        "regen_map_power": "regen_map_power_csv",
        "rint_map": "rint_map_csv",
        "panel_eff_map": "panel_eff_map_csv",
        "mppt_eff_map": "mppt_eff_map_csv",
        "ocv_soc_map": "ocv_soc_map_csv",
    }
    explicit_grounded_assets: Dict[str, Path] = {}
    for model_key, manifest_key in path_key_map.items():
        raw = str(grounded.get(manifest_key, "") or "").strip()
        if raw:
            explicit_grounded_assets[model_key] = resolve_relative(package_dir, raw)

    if explicit_grounded_assets:
        if "drive_map_eco" not in explicit_grounded_assets and "drive_eff_map" in explicit_grounded_assets:
            explicit_grounded_assets["drive_map_eco"] = explicit_grounded_assets["drive_eff_map"]
        if "drive_map_power" not in explicit_grounded_assets and "drive_eff_map" in explicit_grounded_assets:
            explicit_grounded_assets["drive_map_power"] = explicit_grounded_assets["drive_eff_map"]
        if "regen_map_eco" not in explicit_grounded_assets and "regen_eff_map" in explicit_grounded_assets:
            explicit_grounded_assets["regen_map_eco"] = explicit_grounded_assets["regen_eff_map"]
        if "regen_map_power" not in explicit_grounded_assets and "regen_eff_map" in explicit_grounded_assets:
            explicit_grounded_assets["regen_map_power"] = explicit_grounded_assets["regen_eff_map"]
        required = {"drive_eff_map", "regen_eff_map", "rint_map", "panel_eff_map", "mppt_eff_map", "ocv_soc_map"}
        missing = sorted(required.difference(explicit_grounded_assets))
        if missing:
            raise ValueError(
                "grounded_sources declares explicit maps but is missing required entries: "
                + ", ".join(missing)
            )

    grounded_summary_payload = load_yaml_if_exists(grounded_summary_path)
    if grounded_summary_path is not None:
        grounded_summary_payload["summary_yaml"] = relpath_from(package_dir, grounded_summary_path)

    actual_event_payload = load_yaml_if_exists(actual_event_path)
    terminal_anchor_payload = load_yaml_if_exists(terminal_anchor_path)
    terminal_anchor_override = _terminal_anchor_from_payload(terminal_anchor_payload)

    external_documents = evidence.get("external_documents", [])
    if not isinstance(external_documents, list):
        external_documents = [external_documents]

    return {
        "inputs": inputs,
        "options": options,
        "grounded_sources": grounded,
        "evidence": evidence,
        "actual_event_path": actual_event_path,
        "counterfactual_event_path": counterfactual_event_path,
        "terminal_anchor_path": terminal_anchor_path,
        "grounded_summary_path": grounded_summary_path,
        "source_inventory_path": source_inventory_path,
        "notes_markdown_path": notes_markdown_path,
        "explicit_grounded_assets": explicit_grounded_assets,
        "grounded_summary_payload": grounded_summary_payload,
        "actual_event_payload": actual_event_payload,
        "terminal_anchor_override": terminal_anchor_override,
        "external_documents": external_documents,
    }


def hampel_mask(series: pd.Series, *, window: int, n_sigma: float, min_abs: float) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce").astype(float)
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    med = x.rolling(window, center=True, min_periods=1).median()
    abs_dev = (x - med).abs()
    mad = abs_dev.rolling(window, center=True, min_periods=1).median()
    scale = (1.4826 * mad).clip(lower=max(1.0e-6, float(min_abs) * 0.25))
    return abs_dev > np.maximum(float(min_abs), float(n_sigma) * scale)


def apply_sensor_quality_annotations(
    work: pd.DataFrame,
    *,
    base_model,
    options: dict | None = None,
) -> pd.DataFrame:
    options = options if isinstance(options, dict) else {}
    sensor_cfg = options.get("sensor_filter", {}) if isinstance(options.get("sensor_filter", {}), dict) else {}
    if sensor_cfg.get("enabled", True) is False:
        return work

    out = work.copy()
    for key in ("exclude_power_fit", "exclude_voltage_fit", "exclude_weather_fit"):
        if key not in out.columns:
            out[key] = False
        out[key] = out[key].fillna(False).astype(bool)
    if "exclude_reason" not in out.columns:
        out["exclude_reason"] = ""

    invalid_v_threshold = float(sensor_cfg.get("invalid_voltage_threshold_v", INVALID_PACK_VOLTAGE_MIN_V))
    current_limit_margin_a = float(sensor_cfg.get("charge_current_limit_margin_a", 2.0))
    current_spike_window = int(sensor_cfg.get("current_spike_window", 9))
    current_spike_sigma = float(sensor_cfg.get("current_spike_sigma", 4.0))
    current_spike_min_abs_a = float(sensor_cfg.get("current_spike_min_abs_a", 4.0))
    power_spike_window = int(sensor_cfg.get("power_spike_window", 9))
    power_spike_sigma = float(sensor_cfg.get("power_spike_sigma", 4.0))
    power_spike_min_abs_w = float(sensor_cfg.get("power_spike_min_abs_w", 400.0))
    voltage_slew_max_vps = float(sensor_cfg.get("voltage_slew_max_vps", 0.20))
    voltage_slew_low_current_a = float(sensor_cfg.get("voltage_slew_low_current_a", 2.5))
    voltage_spike_window = int(sensor_cfg.get("voltage_spike_window", 9))
    voltage_spike_sigma = float(sensor_cfg.get("voltage_spike_sigma", 4.0))
    voltage_spike_min_abs_v = float(sensor_cfg.get("voltage_spike_min_abs_v", 2.0))

    invalid_v = np.isfinite(out["battery_voltage_v"]) & (out["battery_voltage_v"] < invalid_v_threshold)
    if invalid_v.any():
        out.loc[invalid_v, "exclude_voltage_fit"] = True
        out.loc[invalid_v, "exclude_power_fit"] = True
        _append_reason_column(out, invalid_v, "invalid_pack_voltage_sensor")

    voltage = pd.to_numeric(out["battery_voltage_v"], errors="coerce")
    current = pd.to_numeric(out["battery_current_a"], errors="coerce")
    dt_sec = pd.to_numeric(out["dt_sec"], errors="coerce").replace(0.0, np.nan)
    voltage_slew_vps = voltage.diff().abs() / dt_sec
    low_current_pair = (
        (current.abs() <= voltage_slew_low_current_a)
        & (current.shift(1).abs() <= voltage_slew_low_current_a)
    )
    impossible_voltage_slew = (
        voltage_slew_vps > voltage_slew_max_vps
    ) & low_current_pair & (~invalid_v) & (~invalid_v.shift(1, fill_value=True))
    if impossible_voltage_slew.any():
        out.loc[impossible_voltage_slew, "exclude_voltage_fit"] = True
        out.loc[impossible_voltage_slew, "exclude_power_fit"] = True
        _append_reason_column(out, impossible_voltage_slew, "impossible_pack_voltage_slew")

    voltage_spike = hampel_mask(
        voltage,
        window=voltage_spike_window,
        n_sigma=voltage_spike_sigma,
        min_abs=voltage_spike_min_abs_v,
    ) & (current.abs() <= voltage_slew_low_current_a) & (~invalid_v)
    if voltage_spike.any():
        out.loc[voltage_spike, "exclude_voltage_fit"] = True
        out.loc[voltage_spike, "exclude_power_fit"] = True
        _append_reason_column(out, voltage_spike, "battery_voltage_hampel_spike")

    charge_floor_a = float(getattr(base_model.p, "I_chg_min", -16.5)) - current_limit_margin_a
    impossible_charge = np.isfinite(out["battery_current_a"]) & (out["battery_current_a"] < charge_floor_a)
    if impossible_charge.any():
        out.loc[impossible_charge, "exclude_power_fit"] = True
        _append_reason_column(out, impossible_charge, "charge_current_limit_exceeded")

    current_spike = hampel_mask(
        out["battery_current_a"],
        window=current_spike_window,
        n_sigma=current_spike_sigma,
        min_abs=current_spike_min_abs_a,
    ) & np.isfinite(out["battery_current_a"])
    if current_spike.any():
        out.loc[current_spike, "exclude_power_fit"] = True
        _append_reason_column(out, current_spike, "battery_current_hampel_spike")

    power_spike = hampel_mask(
        out["battery_power_w_obs"],
        window=power_spike_window,
        n_sigma=power_spike_sigma,
        min_abs=power_spike_min_abs_w,
    ) & np.isfinite(out["battery_power_w_obs"])
    if power_spike.any():
        out.loc[power_spike, "exclude_power_fit"] = True
        _append_reason_column(out, power_spike, "battery_power_hampel_spike")

    return out


def polarization_current_trace(
    replay: pd.DataFrame,
    *,
    current_column: str,
    tau_sec: float,
) -> np.ndarray:
    """Return the 1-RC branch current state immediately before each sample."""
    current = pd.to_numeric(replay[current_column], errors="coerce").to_numpy(dtype=float)
    current = np.where(np.isfinite(current), current, 0.0)
    time_utc = pd.to_datetime(replay["time_utc"], utc=True, errors="coerce")
    dt_sec = time_utc.diff().dt.total_seconds().to_numpy(dtype=float)
    segment_starts = replay_segment_start_mask(replay)
    state = np.zeros(len(replay), dtype=float)
    tau = max(float(tau_sec), 1.0e-6)
    for idx in range(1, len(replay)):
        if segment_starts[idx] or not np.isfinite(dt_sec[idx]) or dt_sec[idx] <= 0.0:
            state[idx] = 0.0
            continue
        dt = min(float(dt_sec[idx]), 60.0)
        alpha = math.exp(-dt / tau)
        state[idx] = alpha * state[idx - 1] + (1.0 - alpha) * current[idx - 1]
    return state


def fit_battery_polarization(replay: pd.DataFrame) -> Dict[str, Any]:
    """Fit a bounded one-RC voltage branch after static DCIR identification."""
    residual = (
        pd.to_numeric(replay["battery_voltage_v_obs"], errors="coerce")
        - pd.to_numeric(replay["battery_voltage_v_pred"], errors="coerce")
    ).to_numpy(dtype=float)
    excluded = replay.get("exclude_voltage_fit", pd.Series(False, index=replay.index)).fillna(True).astype(bool).to_numpy()
    base_valid = np.isfinite(residual) & ~excluded
    if int(base_valid.sum()) < 500:
        return {
            "adopted": False,
            "reason": "insufficient_valid_voltage_samples",
            "sample_count": int(base_valid.sum()),
            "r_polarization_ohm": 0.0,
            "tau_sec": 60.0,
            "rmse_before_v": float("nan"),
            "rmse_after_v": float("nan"),
        }

    best: Dict[str, float] | None = None
    for tau_sec in np.geomspace(10.0, 600.0, 81):
        state = polarization_current_trace(
            replay,
            current_column="battery_current_a_obs",
            tau_sec=float(tau_sec),
        )
        valid = base_valid & np.isfinite(state)
        denom = float(np.dot(state[valid], state[valid]))
        if denom <= 1.0e-12:
            continue
        # V_dynamic = V_static - Rp*x, hence residual_dynamic = residual + Rp*x.
        rp_ohm = float(np.clip(-np.dot(residual[valid], state[valid]) / denom, 0.0, 0.12))
        corrected = residual[valid] + rp_ohm * state[valid]
        rmse = float(np.sqrt(np.mean(corrected ** 2)))
        if best is None or rmse < best["rmse_after_v"]:
            best = {
                "r_polarization_ohm": rp_ohm,
                "tau_sec": float(tau_sec),
                "rmse_after_v": rmse,
            }

    rmse_before = float(np.sqrt(np.mean(residual[base_valid] ** 2)))
    if best is None:
        return {
            "adopted": False,
            "reason": "no_finite_candidate",
            "sample_count": int(base_valid.sum()),
            "r_polarization_ohm": 0.0,
            "tau_sec": 60.0,
            "rmse_before_v": rmse_before,
            "rmse_after_v": rmse_before,
        }
    improvement = rmse_before - float(best["rmse_after_v"])
    adopted = bool(best["r_polarization_ohm"] >= 0.001 and improvement >= 0.005)
    return {
        "adopted": adopted,
        "reason": "bounded_1rc_improves_conditioned_voltage_rmse" if adopted else "improvement_below_adoption_threshold",
        "sample_count": int(base_valid.sum()),
        "r_polarization_ohm": float(best["r_polarization_ohm"] if adopted else 0.0),
        "tau_sec": float(best["tau_sec"]),
        "rmse_before_v": rmse_before,
        "rmse_after_v": float(best["rmse_after_v"] if adopted else rmse_before),
        "rmse_improvement_v": float(improvement if adopted else 0.0),
        "method": "bounded deterministic tau grid with closed-form least-squares Rp on observed-current replay",
    }


def apply_battery_polarization(
    replay: pd.DataFrame,
    dynamic_fit: Dict[str, Any],
    *,
    current_column: str,
) -> pd.DataFrame:
    out = replay.copy()
    out["battery_voltage_v_pred_static"] = pd.to_numeric(
        out["battery_voltage_v_pred"], errors="coerce"
    )
    if not bool(dynamic_fit.get("adopted", False)):
        out["battery_polarization_v"] = 0.0
        return out
    state = polarization_current_trace(
        out,
        current_column=current_column,
        tau_sec=float(dynamic_fit["tau_sec"]),
    )
    polarization_v = float(dynamic_fit["r_polarization_ohm"]) * state
    out["battery_polarization_v"] = polarization_v
    out["battery_voltage_v_pred"] = out["battery_voltage_v_pred_static"] - polarization_v
    return out


def resolve_fit_plan(options: dict | None, *, quality: str) -> Dict[str, Any]:
    options = options if isinstance(options, dict) else {}
    quality_norm = str(quality or options.get("fit_quality", "standard")).strip().lower()
    if quality_norm not in FIT_QUALITY_PRESETS:
        quality_norm = "standard"
    plan = dict(FIT_QUALITY_PRESETS[quality_norm])
    key_map = {
        "battery_restart_count": "battery_restart_count",
        "battery_maxiter": "battery_maxiter",
        "motion_restart_count": "motion_restart_count",
        "motion_maxiter": "motion_maxiter",
        "joint_restart_count": "joint_restart_count",
        "joint_random_start_count": "joint_random_start_count",
        "joint_local_topk": "joint_local_topk",
        "joint_maxiter": "joint_maxiter",
        "fit_stride": "fit_stride",
        "allow_map_shape_fit": "allow_map_shape_fit",
        "post_refine_enabled": "post_refine_enabled",
    }
    for out_key, opt_key in key_map.items():
        if opt_key in options:
            plan[out_key] = options[opt_key]
    plan["quality"] = quality_norm
    plan["sensor_filter"] = options.get("sensor_filter", {})
    return plan


def resolve_identification_output_layout(
    package_dir: Path,
    profile_cfg: dict,
    *,
    output_tag_override: str | None = None,
) -> Dict[str, Path | str]:
    identification_cfg = profile_cfg.get("identification", {}) or {}
    output_root = resolve_relative(
        package_dir,
        str(identification_cfg.get("output_dir", "outputs/identification") or "outputs/identification"),
    )
    raw_tag = output_tag_override
    if raw_tag is None:
        raw_tag = str(identification_cfg.get("output_tag", "") or "")
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw_tag).strip()).strip("._")
    run_root = output_root / "runs" / tag if tag else output_root
    report_root = run_root / "reports" if tag else package_dir / "outputs" / "reports"
    return {
        "tag": tag,
        "output_root": output_root,
        "run_root": run_root,
        "report_root": report_root,
        "grounded_maps": run_root / "grounded_base_maps",
        "adopted_maps": run_root / "adopted_maps",
    }


def load_ocv_df(profile_cfg: dict, profile_yaml: Path) -> pd.DataFrame:
    raw = str((profile_cfg.get("paths", {}) or {}).get("ocv_soc_map", "") or "").strip()
    if not raw:
        raise FileNotFoundError("profile.paths.ocv_soc_map is required")
    ocv_path = resolve_relative(profile_yaml.parent, raw)
    return pd.read_csv(ocv_path)


def build_source_map_assets(profile_cfg: dict, profile_yaml: Path) -> Dict[str, Path]:
    base_dir = profile_yaml.parent
    paths = profile_cfg.get("paths", {}) or {}

    def rel(key: str, fallback: str | None = None) -> Path:
        raw = str(paths.get(key, fallback or "") or "").strip()
        if not raw:
            raise FileNotFoundError(f"profile.paths.{key} is required")
        return resolve_relative(base_dir, raw)

    return {
        "drive_eff_map": rel("drive_eff_map"),
        "drive_map_eco": rel("drive_map_eco", paths.get("drive_eff_map", "")),
        "drive_map_power": rel("drive_map_power", paths.get("drive_eff_map", "")),
        "regen_eff_map": rel("regen_eff_map"),
        "regen_map_eco": rel("regen_map_eco", paths.get("regen_eff_map", "")),
        "regen_map_power": rel("regen_map_power", paths.get("regen_eff_map", "")),
        "rint_map": rel("rint_map"),
        "panel_eff_map": rel("panel_eff_map"),
        "mppt_eff_map": rel("mppt_eff_map"),
        "ocv_soc_map": rel("ocv_soc_map"),
    }


def apply_actual_event_annotations(work: pd.DataFrame, payload: dict | None) -> pd.DataFrame:
    if not isinstance(payload, dict):
        return work
    events = payload.get("events", payload)
    if not isinstance(events, list) or not events:
        return work
    out = work.copy()
    for key in ("exclude_power_fit", "exclude_voltage_fit", "exclude_weather_fit"):
        if key not in out.columns:
            out[key] = False
        out[key] = out[key].fillna(False).astype(bool)
    if "exclude_reason" not in out.columns:
        out["exclude_reason"] = ""
    time_utc = pd.to_datetime(out["time_utc"], format="mixed", utc=True, errors="coerce")
    for event in events:
        if not isinstance(event, dict):
            continue
        raw_start = str(event.get("start_local", "") or "").strip()
        raw_end = str(event.get("end_local", "") or "").strip()
        if not raw_start or not raw_end:
            continue
        tz_name = str(event.get("timezone", TIMEZONE_LOCAL.key if hasattr(TIMEZONE_LOCAL, "key") else "Australia/Darwin") or "Australia/Darwin")
        try:
            start_utc = pd.Timestamp(raw_start).tz_localize(tz_name).tz_convert("UTC")
            end_utc = pd.Timestamp(raw_end).tz_localize(tz_name).tz_convert("UTC")
        except Exception:
            continue
        mask = (time_utc >= start_utc) & (time_utc <= end_utc)
        if not mask.any():
            continue
        fit_flags = event.get("fit_flags", {}) if isinstance(event.get("fit_flags", {}), dict) else {}
        reason = str(event.get("label", event.get("kind", "actual_event")) or "actual_event")
        touched = False
        for key in ("exclude_power_fit", "exclude_voltage_fit", "exclude_weather_fit"):
            if bool(fit_flags.get(key, False)):
                out.loc[mask, key] = True
                touched = True
        if touched:
            _append_reason_column(out, mask, reason)
    return out


def truncate_at_retire_event(work: pd.DataFrame, payload: dict | None) -> pd.DataFrame:
    """End historical replay at the first authoritative retirement timestamp."""
    if not isinstance(payload, dict):
        return work
    events = payload.get("events", payload)
    if not isinstance(events, list):
        return work
    cutoffs: list[pd.Timestamp] = []
    for event in events:
        if not isinstance(event, dict) or str(event.get("kind", "")).strip().lower() != "retire_event":
            continue
        raw_start = str(event.get("start_local", "") or "").strip()
        if not raw_start:
            continue
        tz_name = str(event.get("timezone", "Australia/Darwin") or "Australia/Darwin")
        try:
            cutoffs.append(pd.Timestamp(raw_start).tz_localize(tz_name).tz_convert("UTC"))
        except Exception:
            continue
    if not cutoffs:
        return work
    cutoff = min(cutoffs)
    time_utc = pd.to_datetime(work["time_utc"], format="mixed", utc=True, errors="coerce")
    retained = work.loc[time_utc <= cutoff].copy()
    if retained.empty:
        raise ValueError(f"retire-event cutoff {cutoff.isoformat()} removed the complete replay")
    return retained.reset_index(drop=True)


def normalize_generic_log(
    log_csv: Path,
    *,
    actual_event_payload: dict | None = None,
    base_model=None,
    options: dict | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(log_csv, low_memory=False)
    if "time_utc" not in df.columns:
        raise ValueError("normalized replay log must contain time_utc")
    work = df.copy()
    work["time_utc"] = pd.to_datetime(work["time_utc"], format="mixed", utc=True)
    work = work.sort_values("time_utc").reset_index(drop=True)

    required_defaults = {
        "s_km": np.nan,
        "speed_kmh": 0.0,
        "slope_pct": 0.0,
        "route_heading_deg": 0.0,
        "headwind_archive_ms": 0.0,
        "GHI_archive": 0.0,
        "Tamb_archive_C": 25.0,
        "solar_power_w_obs": 0.0,
        "battery_power_w_obs": 0.0,
        "battery_current_a": 0.0,
        "battery_voltage_v": np.nan,
        "lat": np.nan,
        "lon": np.nan,
    }
    for key, value in required_defaults.items():
        if key not in work.columns:
            work[key] = value

    if "dt_sec" not in work.columns:
        dt = work["time_utc"].diff().dt.total_seconds().fillna(0.0)
        if len(dt) >= 2 and dt.iloc[0] <= 0.0:
            dt.iloc[0] = float(np.nanmedian(dt.iloc[1:].replace(0.0, np.nan).dropna())) if len(dt.iloc[1:].dropna()) else 5.0
        work["dt_sec"] = dt.clip(lower=0.0).fillna(5.0)
    if "time_local" not in work.columns:
        work["time_local"] = work["time_utc"].dt.tz_convert(TIMEZONE_LOCAL).astype(str)
    if "day" not in work.columns:
        work["day"] = (work["time_utc"].dt.normalize() - work["time_utc"].dt.normalize().min()).dt.days + 1
    for key in ("exclude_power_fit", "exclude_voltage_fit", "exclude_weather_fit"):
        if key not in work.columns:
            work[key] = False
        work[key] = work[key].fillna(False).astype(bool)
    if "exclude_reason" not in work.columns:
        work["exclude_reason"] = ""
    if "GHI_effective" not in work.columns:
        work["GHI_effective"] = work["GHI_archive"]
    if "Tcell_effective_C" not in work.columns:
        work["Tcell_effective_C"] = work["Tamb_archive_C"] + 0.03 * pd.to_numeric(work["GHI_effective"], errors="coerce").fillna(0.0)
    if "headwind_effective_ms" not in work.columns:
        work["headwind_effective_ms"] = work["headwind_archive_ms"]
    numeric_cols = [
        "s_km",
        "speed_kmh",
        "slope_pct",
        "route_heading_deg",
        "headwind_archive_ms",
        "headwind_effective_ms",
        "GHI_archive",
        "GHI_effective",
        "Tamb_archive_C",
        "Tcell_effective_C",
        "solar_power_w_obs",
        "battery_power_w_obs",
        "battery_current_a",
        "battery_voltage_v",
        "dt_sec",
        "lat",
        "lon",
    ]
    for key in numeric_cols:
        work[key] = pd.to_numeric(work[key], errors="coerce")
    speed_ms = work["speed_kmh"].fillna(0.0) / 3.6
    dt = work["dt_sec"].replace(0.0, np.nan)
    accel = speed_ms.diff() / dt
    segment_start = work["day"].ne(work["day"].shift(1))
    time_gap = work["time_utc"].diff().dt.total_seconds().fillna(0.0) > 7200.0
    accel.loc[segment_start | time_gap] = 0.0
    work["accel_ms2"] = (
        accel.replace([np.inf, -np.inf], np.nan)
        .rolling(5, center=True, min_periods=1)
        .median()
        .fillna(0.0)
        .clip(lower=-1.5, upper=1.5)
    )
    work = apply_actual_event_annotations(work, actual_event_payload)
    work = truncate_at_retire_event(work, actual_event_payload)
    if base_model is not None:
        work = apply_sensor_quality_annotations(work, base_model=base_model, options=options)
    return work


def build_terminal_anchor(log_df: pd.DataFrame, ocv_df: pd.DataFrame, base_model, anchor_km: float) -> Dict[str, float]:
    valid = (
        np.isfinite(log_df["battery_voltage_v"])
        & np.isfinite(log_df["battery_current_a"])
        & np.isfinite(log_df["Tamb_archive_C"])
        & np.isfinite(log_df["s_km"])
        & (log_df["battery_voltage_v"] >= INVALID_PACK_VOLTAGE_MIN_V)
        & (~log_df["exclude_voltage_fit"].fillna(False).astype(bool))
    )
    window = log_df.loc[valid & (np.abs(log_df["s_km"] - float(anchor_km)) <= 1.5)].copy()
    if window.empty:
        window = log_df.loc[valid].tail(6).copy()
    else:
        window = window.tail(min(6, len(window))).copy()
    soc_targets = [
        infer_soc_from_loaded_state(
            float(row.battery_voltage_v),
            float(row.battery_current_a),
            float(row.Tamb_archive_C),
            ocv_df,
            base_model,
        )
        for row in window.itertuples(index=False)
    ]
    return {
        "count": int(len(window)),
        "s_km": float(window["s_km"].median()),
        "time_utc": pd.to_datetime(window["time_utc"].iloc[-1], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "voltage_v": float(window["battery_voltage_v"].median()),
        "current_a": float(window["battery_current_a"].median()),
        "temp_c": float(window["Tamb_archive_C"].median()),
        "soc_target": float(np.nanmedian(np.asarray(soc_targets, dtype=float))),
    }


def terminal_metrics(
    replay_df: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model,
    batt: BatteryFitResult,
    anchor_km: float,
    *,
    terminal_anchor: dict | None = None,
) -> Dict[str, float]:
    valid = (
        np.isfinite(replay_df["battery_voltage_v_obs"])
        & np.isfinite(replay_df["battery_current_a_obs"])
        & np.isfinite(replay_df["Tamb_C"])
        & np.isfinite(replay_df["s_km"])
        & (replay_df["battery_voltage_v_obs"] >= INVALID_PACK_VOLTAGE_MIN_V)
        & (~replay_df["exclude_voltage_fit"].fillna(False).astype(bool))
    )
    window = replay_df.loc[valid & (np.abs(replay_df["s_km"] - float(anchor_km)) <= 1.5)].copy()
    if window.empty:
        window = replay_df.loc[valid].tail(6).copy()
    else:
        window = window.tail(min(6, len(window))).copy()
    terminal_anchor = terminal_anchor if isinstance(terminal_anchor, dict) else {}
    if "soc_target" in terminal_anchor and terminal_anchor.get("soc_target") not in (None, ""):
        soc_obs_value = float(terminal_anchor["soc_target"])
    else:
        soc_obs = [
            infer_soc_from_loaded_state(
                float(row.battery_voltage_v_obs),
                float(row.battery_current_a_obs),
                float(row.Tamb_C),
                ocv_df,
                base_model,
                rint_scale=float(batt.rint_scale),
                r_line_ohm=float(batt.r_line_ohm),
            )
            for row in window.itertuples(index=False)
        ]
        soc_obs_value = float(np.nanmedian(np.asarray(soc_obs, dtype=float)))
    return {
        "retire_anchor_s_km": float(window["s_km"].median()),
        "retire_anchor_voltage_obs_v": float(window["battery_voltage_v_obs"].median()),
        "retire_anchor_voltage_pred_v": float(window["battery_voltage_v_pred"].median()),
        "retire_anchor_soc_obs": soc_obs_value,
        "retire_anchor_soc_pred": float(window["soc_pred"].median()),
        "retire_anchor_soc_error": float(window["soc_pred"].median() - soc_obs_value),
    }


def replay_day_metrics(replay_df: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for day, group in replay_df.groupby("day", dropna=False):
        power_mask = ~group["exclude_power_fit"]
        volt_mask = ~group["exclude_voltage_fit"]
        power_resid = group.loc[power_mask, "battery_power_w_obs"] - group.loc[power_mask, "battery_power_w_pred"]
        volt_resid = group.loc[volt_mask, "battery_voltage_v_obs"] - group.loc[volt_mask, "battery_voltage_v_pred"]
        rows.append(
            {
                "day": int(day) if pd.notna(day) else -1,
                "distance_end_km": float(pd.to_numeric(group["s_km"], errors="coerce").max()),
                "final_soc_pred": float(pd.to_numeric(group["soc_pred"], errors="coerce").iloc[-1]),
                "power_rmse_clean_w": float(np.sqrt(np.mean(power_resid.to_numpy(dtype=float) ** 2))) if len(power_resid) else float("nan"),
                "voltage_rmse_clean_v": float(np.sqrt(np.mean(volt_resid.to_numpy(dtype=float) ** 2))) if len(volt_resid) else float("nan"),
                "excluded_power_points": int(pd.to_numeric(group["exclude_power_fit"], errors="coerce").fillna(False).astype(bool).sum()),
                "excluded_voltage_points": int(pd.to_numeric(group["exclude_voltage_fit"], errors="coerce").fillna(False).astype(bool).sum()),
            }
        )
    return rows


def identification_selection_score(metrics: Dict[str, float]) -> float:
    power_term = float(metrics.get("power_rmse_clean_w", float("inf")))
    voltage_term = 12.0 * float(
        metrics.get("battery_conditional_voltage_rmse_clean_v", metrics.get("voltage_rmse_clean_v", float("inf")))
    )
    terminal_term = 160.0 * abs(
        float(
            metrics.get(
                "battery_conditional_retire_anchor_soc_error",
                metrics.get("retire_anchor_soc_error", 0.0),
            )
        )
    )
    fit_window_term = 0.35 * float(metrics.get("power_rmse_fit_window_w", power_term))
    return power_term + voltage_term + terminal_term + fit_window_term


def condition_vehicle_fit_on_measured_pv(frame: pd.DataFrame) -> pd.DataFrame:
    """Use measured array power when identifying vehicle-side coefficients.

    Forecast/PV-map error is validated separately.  Feeding predicted PV into the
    vehicle fit otherwise lets a cloudy-day irradiance error masquerade as CdA,
    rolling resistance, or drivetrain-efficiency error.
    """
    out = frame.copy()
    predicted = pd.to_numeric(out.get("solar_power_w_model"), errors="coerce")
    measured = pd.to_numeric(out.get("solar_power_w_obs"), errors="coerce")
    if predicted is None or measured is None:
        return out
    measured = measured.clip(lower=0.0)
    usable = measured.notna()
    out["solar_power_w_forecast_model"] = predicted
    out["solar_power_w_model"] = predicted.where(~usable, measured)
    out["vehicle_fit_solar_source"] = np.where(usable, "measured", "forecast_fallback")
    return out


def add_end_to_end_metrics(primary: Dict[str, float], end_to_end: Dict[str, float]) -> Dict[str, float]:
    out = dict(primary)
    for key, value in end_to_end.items():
        out[f"end_to_end_{key}"] = value
    out["vehicle_fit_solar_source"] = "measured_when_available"
    out["end_to_end_solar_source"] = "weather_and_pv_model"
    return out


def add_battery_conditional_metrics(primary: Dict[str, float], conditional: Dict[str, float]) -> Dict[str, float]:
    out = dict(primary)
    for key, value in conditional.items():
        out[f"battery_conditional_{key}"] = value
    out["battery_conditional_source"] = "observed_pack_power_and_current"
    return out


def write_replay_csv(frame: pd.DataFrame, output_path: Path, *, chunk_rows: int = 5000) -> None:
    """Write large replay tables without materializing a full string copy."""
    ensure_dir(output_path.parent)
    rows = max(1, int(chunk_rows))
    for start in range(0, len(frame), rows):
        chunk = frame.iloc[start : start + rows].copy()
        chunk["time_utc"] = pd.to_datetime(
            chunk["time_utc"], format="mixed", utc=True
        ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        chunk.to_csv(
            output_path,
            index=False,
            mode="w" if start == 0 else "a",
            header=start == 0,
        )


def apply_fit_to_cfg(
    cfg: dict,
    *,
    package_dir: Path,
    map_assets: Dict[str, Path],
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    observed_log_csv: Path,
    battery_dynamic_fit: Dict[str, Any] | None = None,
    sync_sim_soc0: bool = False,
) -> dict:
    cfg.setdefault("paths", {})
    for key, path in map_assets.items():
        cfg["paths"][key] = os.path.relpath(path, package_dir).replace("\\", "/")
    cfg["paths"]["progress_reference_csv"] = os.path.relpath(observed_log_csv, package_dir).replace("\\", "/")

    model = cfg.setdefault("model", {})
    model["CdA"] = round(float(mot.cda), 6)
    model["Crr"] = round(float(mot.crr), 6)
    model["P_aux"] = round(float(mot.p_aux_w), 3)
    model["P_aux_stopped"] = round(float(mot.p_aux_w), 3)
    model["P_aux_night"] = 0.0
    model.setdefault("aux_night_ghi_threshold_wm2", 20.0)
    model["panel_gain"] = round(float(pv.panel_gain), 6)
    model["grade_scale"] = round(float(mot.grade_scale), 6)
    model["drive_eff_scale"] = round(float(mot.drive_eff_scale), 6)
    model["regen_eff_scale"] = round(float(mot.drive_eff_scale), 6)
    model["rint_scale"] = round(float(batt.rint_scale), 6)
    model["r_line_ohm"] = round(float(batt.r_line_ohm), 6)
    model["eta_charge"] = round(float(batt.eta_charge), 6)
    model["E_nom_Wh"] = round(float(batt.e_nom_wh), 3)
    model["Q_nom_Ah"] = round(float(batt.e_nom_wh) / BATTERY_NOMINAL_VOLTAGE_V, 6)
    dynamic = battery_dynamic_fit or {}
    model["r_polarization_ohm"] = round(float(dynamic.get("r_polarization_ohm", 0.0)), 6)
    model["polarization_tau_sec"] = round(float(dynamic.get("tau_sec", 60.0)), 6)
    model["headwind_gain"] = round(float(mot.headwind_gain), 6)

    # The fitted SoC is the latent initial state of the historical replay.  It is
    # not the initial charge selected for a future race simulation.  Keep both
    # quantities explicit so identification cannot silently change operations.
    identification = cfg.setdefault("identification", {})
    identification["fitted_replay_soc0"] = round(float(batt.soc0), 6)

    sim = cfg.setdefault("simulation", {})
    soc_max = float(model.get("soc_max", 0.98))
    if sync_sim_soc0:
        sim["soc0"] = round(float(np.clip(batt.soc0, 0.80, soc_max)), 4)
    live = cfg.setdefault("live", {})
    autocal = live.setdefault("autocal", {})
    autocal["aux_power_w_init"] = round(float(mot.p_aux_w), 3)
    weather = live.setdefault("weather", {})
    weather["tcell_gain"] = round(float(pv.tcell_gain_c_per_wm2), 6)
    return cfg


def update_profile(
    profile_yaml: Path,
    cfg: dict,
    map_assets: Dict[str, Path],
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    observed_log_csv: Path,
    battery_dynamic_fit: Dict[str, Any] | None = None,
) -> None:
    package_dir = profile_yaml.parent
    cfg = apply_fit_to_cfg(
        cfg,
        package_dir=package_dir,
        map_assets=map_assets,
        pv=pv,
        batt=batt,
        mot=mot,
        battery_dynamic_fit=battery_dynamic_fit,
        observed_log_csv=observed_log_csv,
        sync_sim_soc0=False,
    )
    with profile_yaml.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def sync_canonical_fullsim_profile(
    package_dir: Path,
    *,
    map_assets: Dict[str, Path],
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    observed_log_csv: Path,
    battery_dynamic_fit: Dict[str, Any] | None = None,
) -> Path | None:
    fullsim_yaml = package_dir / "profile_fullsim_selflearned.yaml"
    if not fullsim_yaml.exists():
        return None
    with fullsim_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"fullsim profile must be a mapping: {fullsim_yaml}")
    cfg = apply_fit_to_cfg(
        cfg,
        package_dir=package_dir,
        map_assets=map_assets,
        pv=pv,
        batt=batt,
        mot=mot,
        battery_dynamic_fit=battery_dynamic_fit,
        observed_log_csv=observed_log_csv,
        sync_sim_soc0=False,
    )
    with fullsim_yaml.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return fullsim_yaml


def write_generic_summary(
    package_dir: Path,
    manifest_path: Path,
    profile_yaml: Path,
    map_assets: Dict[str, Path],
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    metrics: Dict[str, float],
    terminal_anchor: Dict[str, float],
    stage_anchors: list[dict],
    map_shape_fit: Dict[str, object],
    post_refine: PostRefineResult,
    day_metrics: list[dict],
    battery_dynamic_fit: Dict[str, Any] | None = None,
    fit_plan: dict | None = None,
    manifest_context: dict | None = None,
    output_dir: Path | None = None,
    replay_csv: Path | None = None,
    battery_conditioned_replay_csv: Path | None = None,
    end_to_end_replay_csv: Path | None = None,
) -> Path:
    output_dir = output_dir or package_dir / "outputs" / "identification"
    out_path = output_dir / f"{package_dir.name}_generic_fit_summary.yaml"
    ensure_dir(out_path.parent)
    payload = {
        "builder": "generic_replay_mle",
        "manifest_yaml": os.path.relpath(manifest_path, package_dir).replace("\\", "/"),
        "profile_yaml": os.path.relpath(profile_yaml, package_dir).replace("\\", "/"),
        "active_maps": {key: os.path.relpath(path, package_dir).replace("\\", "/") for key, path in map_assets.items()},
        "pv_fit": pv.__dict__,
        "battery_fit": batt.__dict__,
        "battery_dynamic_fit": dict(battery_dynamic_fit or {}),
        "motion_fit": mot.__dict__,
        "validation_metrics": metrics,
        "validation_protocol": {
            "vehicle_conditional_replay_csv": relpath_from(package_dir, replay_csv),
            "battery_conditioned_replay_csv": relpath_from(package_dir, battery_conditioned_replay_csv),
            "end_to_end_replay_csv": relpath_from(package_dir, end_to_end_replay_csv),
            "vehicle_fit_solar_source": "measured_when_available",
            "battery_conditioned_source": "observed_pack_power_and_current",
            "end_to_end_solar_source": "weather_and_pv_model",
            "restart_soc_anchor": "median_of_valid_stationary_window",
        },
        "terminal_anchor": terminal_anchor,
        "stage_anchors": stage_anchors,
        "day_metrics": day_metrics,
        "map_shape_fit": map_shape_fit,
        "post_refine": post_refine.__dict__,
        "fit_plan": dict(fit_plan or {}),
        "evidence_bundle": {
            "actual_event_yaml": relpath_from(package_dir, (manifest_context or {}).get("actual_event_path")),
            "counterfactual_event_yaml": relpath_from(package_dir, (manifest_context or {}).get("counterfactual_event_path")),
            "terminal_anchor_yaml": relpath_from(package_dir, (manifest_context or {}).get("terminal_anchor_path")),
            "grounded_map_summary_yaml": relpath_from(package_dir, (manifest_context or {}).get("grounded_summary_path")),
            "source_inventory_json": relpath_from(package_dir, (manifest_context or {}).get("source_inventory_path")),
            "notes_markdown": relpath_from(package_dir, (manifest_context or {}).get("notes_markdown_path")),
            "explicit_grounded_assets": {
                key: relpath_from(package_dir, path)
                for key, path in ((manifest_context or {}).get("explicit_grounded_assets") or {}).items()
            },
            "external_documents": list((manifest_context or {}).get("external_documents", [])),
        },
    }
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return out_path


def write_generic_report(
    package_dir: Path,
    profile_yaml: Path,
    manifest_path: Path,
    summary_yaml: Path,
    observed_log_csv: Path,
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    metrics: Dict[str, float],
    post_refine: PostRefineResult,
    map_assets: Dict[str, Path],
    *,
    terminal_anchor: Dict[str, float] | None = None,
    stage_anchors: list[dict] | None = None,
    day_metrics: list[dict] | None = None,
    battery_dynamic_fit: Dict[str, Any] | None = None,
    fit_plan: dict | None = None,
    grounded_map_summary: Dict[str, object] | None = None,
    manifest_context: dict | None = None,
    report_dir: Path | None = None,
    current_maps_path: Path | None = None,
) -> Tuple[Path, Path]:
    report_dir = report_dir or package_dir / "outputs" / "reports"
    ensure_dir(report_dir)
    md_path = report_dir / f"{package_dir.name}_generic_identification_report.md"
    tex_path = report_dir / f"{package_dir.name}_generic_identification_report.tex"
    pdf_path = tex_path.with_suffix(".pdf")
    rel_maps = {key: os.path.relpath(path, package_dir).replace("\\", "/") for key, path in map_assets.items()}
    terminal_anchor = terminal_anchor or {}
    stage_anchors = stage_anchors or []
    day_metrics = day_metrics or []
    battery_dynamic_fit = battery_dynamic_fit or {}
    fit_plan = fit_plan or {}
    grounded_yaml = str((grounded_map_summary or {}).get("summary_yaml", "") or "")
    manifest_context = manifest_context or {}
    evidence_rows = [
        ("actual_event_yaml", relpath_from(package_dir, manifest_context.get("actual_event_path"))),
        ("counterfactual_event_yaml", relpath_from(package_dir, manifest_context.get("counterfactual_event_path"))),
        ("terminal_anchor_yaml", relpath_from(package_dir, manifest_context.get("terminal_anchor_path"))),
        ("grounded_map_summary_yaml", relpath_from(package_dir, manifest_context.get("grounded_summary_path")) or grounded_yaml),
        ("source_inventory_json", relpath_from(package_dir, manifest_context.get("source_inventory_path"))),
        ("notes_markdown", relpath_from(package_dir, manifest_context.get("notes_markdown_path"))),
    ]
    explicit_grounded_assets = {
        key: relpath_from(package_dir, path)
        for key, path in (manifest_context.get("explicit_grounded_assets") or {}).items()
    }
    external_documents = [str(item) for item in manifest_context.get("external_documents", []) if str(item).strip()]
    current_maps_path = current_maps_path or report_dir / "current_maps_and_coefficients.md"
    profile_rel = os.path.relpath(profile_yaml, package_dir).replace("\\", "/")
    manifest_rel = os.path.relpath(manifest_path, package_dir).replace("\\", "/")
    observed_log_rel = os.path.relpath(observed_log_csv, package_dir).replace("\\", "/")
    current_maps_rel_package = os.path.relpath(current_maps_path, package_dir).replace("\\", "/")
    current_maps_rel_report = os.path.relpath(current_maps_path, report_dir).replace("\\", "/")
    summary_rel_package = os.path.relpath(summary_yaml, package_dir).replace("\\", "/")
    summary_rel_report = os.path.relpath(summary_yaml, report_dir).replace("\\", "/")
    manifest_rel_report = os.path.relpath(manifest_path, report_dir).replace("\\", "/")
    observed_log_rel_report = os.path.relpath(observed_log_csv, report_dir).replace("\\", "/")
    md = f"""# {package_dir.name} generic identification report

## Inputs

- profile: `{profile_rel}`
- manifest: `{manifest_rel}`
- normalized replay log: `{observed_log_rel}`

## Adopted coefficients

- panel_gain: `{pv.panel_gain:.6f}`
- tcell_gain_c_per_wm2: `{pv.tcell_gain_c_per_wm2:.6f}`
- soc0: `{batt.soc0:.6f}`
- E_nom_Wh: `{batt.e_nom_wh:.3f}`
- Q_nom_Ah: `{batt.e_nom_wh / BATTERY_NOMINAL_VOLTAGE_V:.6f}`
- rint_scale: `{batt.rint_scale:.6f}`
- r_line_ohm: `{batt.r_line_ohm:.6f}`
- r_polarization_ohm: `{float(battery_dynamic_fit.get('r_polarization_ohm', 0.0)):.6f}`
- polarization_tau_sec: `{float(battery_dynamic_fit.get('tau_sec', 60.0)):.3f}`
- eta_charge: `{batt.eta_charge:.6f}`
- CdA: `{mot.cda:.6f}`
- Crr: `{mot.crr:.6f}`
- P_aux_w: `{mot.p_aux_w:.3f}`
- grade_scale: `{mot.grade_scale:.6f}`
- drive_eff_scale: `{mot.drive_eff_scale:.6f}`
- headwind_gain: `{mot.headwind_gain:.6f}`

## Validation

Vehicle coefficients are identified conditionally on measured array power so
forecast/PV error cannot be absorbed into CdA, Crr, or drivetrain efficiency.
The unprefixed metrics below are that conditional vehicle replay.  Keys beginning
with `end_to_end_` use weather plus the PV model and therefore include forecast/PV
error.  Both datasets are retained; neither is substituted for the other.

- power_rmse_clean_w: `{metrics.get('power_rmse_clean_w', float('nan')):.3f}`
- voltage_rmse_clean_v: `{metrics.get('voltage_rmse_clean_v', float('nan')):.3f}`
- final_soc_pred: `{metrics.get('final_soc_pred', float('nan')):.6f}`
- retire_anchor_soc_obs: `{metrics.get('retire_anchor_soc_obs', float('nan')):.6f}`
- retire_anchor_soc_pred: `{metrics.get('retire_anchor_soc_pred', float('nan')):.6f}`
- retire_anchor_soc_error: `{metrics.get('retire_anchor_soc_error', float('nan')):.6f}`
- end_to_end_power_rmse_clean_w: `{metrics.get('end_to_end_power_rmse_clean_w', float('nan')):.3f}`
- end_to_end_voltage_rmse_clean_v: `{metrics.get('end_to_end_voltage_rmse_clean_v', float('nan')):.3f}`
- end_to_end_final_soc_pred: `{metrics.get('end_to_end_final_soc_pred', float('nan')):.6f}`

## Terminal anchor

- anchor_s_km: `{terminal_anchor.get('s_km', float('nan'))}`
- anchor_time_utc: `{terminal_anchor.get('time_utc', '')}`
- anchor_voltage_v: `{terminal_anchor.get('voltage_v', float('nan'))}`
- anchor_current_a: `{terminal_anchor.get('current_a', float('nan'))}`
- anchor_temp_c: `{terminal_anchor.get('temp_c', float('nan'))}`
- anchor_soc_target: `{terminal_anchor.get('soc_target', float('nan'))}`

## Fit plan

- quality: `{fit_plan.get('quality', '')}`
- battery_restart_count: `{fit_plan.get('battery_restart_count', '')}`
- battery_maxiter: `{fit_plan.get('battery_maxiter', '')}`
- motion_restart_count: `{fit_plan.get('motion_restart_count', '')}`
- motion_maxiter: `{fit_plan.get('motion_maxiter', '')}`
- joint_restart_count: `{fit_plan.get('joint_restart_count', '')}`
- joint_random_start_count: `{fit_plan.get('joint_random_start_count', '')}`
- joint_local_topk: `{fit_plan.get('joint_local_topk', '')}`
- joint_maxiter: `{fit_plan.get('joint_maxiter', '')}`
- fit_stride: `{fit_plan.get('fit_stride', '')}`
- allow_map_shape_fit: `{fit_plan.get('allow_map_shape_fit', '')}`
- post_refine_enabled: `{fit_plan.get('post_refine_enabled', '')}`

## Stage anchors

- stage_anchor_count: `{len(stage_anchors)}`
""" + (
        "\n".join(
            f"- stage_anchor_{idx:02d}: `time={anchor.get('time_utc', '')}, s_km={anchor.get('s_km', float('nan'))}, V={anchor.get('voltage_v', float('nan'))}, I={anchor.get('current_a', float('nan'))}, SoC={anchor.get('soc_target', float('nan'))}, dwell_sec={anchor.get('dwell_sec', float('nan'))}`"
            for idx, anchor in enumerate(stage_anchors, start=1)
        )
        if stage_anchors
        else "- (none)"
    ) + f"""

## Day metrics

""" + (
        "\n".join(
            f"- day {row.get('day', '')}: dist_end={row.get('distance_end_km', float('nan')):.1f} km, final_soc={row.get('final_soc_pred', float('nan')):.4f}, power_rmse={row.get('power_rmse_clean_w', float('nan')):.2f} W, voltage_rmse={row.get('voltage_rmse_clean_v', float('nan')):.3f} V, excluded_power={row.get('excluded_power_points', 0)}, excluded_voltage={row.get('excluded_voltage_points', 0)}"
            for row in day_metrics
        )
        if day_metrics
        else "- (none)"
    ) + f"""

## Evidence bundle

""" + "\n".join(f"- {key}: `{value}`" for key, value in evidence_rows if value) + (
        ("\n" + "\n".join(f"- explicit_{key}: `{value}`" for key, value in explicit_grounded_assets.items())) if explicit_grounded_assets else ""
    ) + (
        ("\n" + "\n".join(f"- external_document: `{value}`" for value in external_documents)) if external_documents else ""
    ) + f"""

## Active maps

""" + "\n".join(f"- {key}: `{value}`" for key, value in rel_maps.items()) + f"""

## Grounded map provenance

- grounded_map_summary_yaml: `{grounded_yaml}`

## Post refinement

- accepted: `{post_refine.accepted}`
- panel_gain_factor: `{post_refine.panel_gain_factor:.5f}`
- cda_factor: `{post_refine.cda_factor:.5f}`
- crr_factor: `{post_refine.crr_factor:.5f}`
- drive_eff_factor: `{post_refine.drive_eff_factor:.5f}`
- headwind_gain_factor: `{post_refine.headwind_gain_factor:.5f}`
- e_nom_factor: `{post_refine.e_nom_factor:.5f}`
- rint_factor: `{post_refine.rint_factor:.5f}`

## Outputs

- fit summary: `{summary_rel_package}`
- current maps and coefficients: `{current_maps_rel_package}`
"""
    md_path.write_text(md, encoding="utf-8", newline="\n")

    tex = f"""
\\documentclass[a4paper,11pt]{{article}}
\\usepackage[top=18mm,bottom=22mm,left=18mm,right=18mm]{{geometry}}
\\usepackage{{fontspec}}
\\usepackage{{xeCJK}}
\\setmainfont{{Times New Roman}}
\\setCJKmainfont{{Yu Gothic}}
\\usepackage{{booktabs}}
\\usepackage{{longtable}}
\\usepackage[unicode]{{hyperref}}
\\title{{Generic Vehicle Identification Report}}
\\author{{solar\\_ws0129-main}}
\\date{{}}
\\begin{{document}}
\\maketitle

\\section{{Inputs}}
\\begin{{itemize}}
  \\item profile: \\path{{project_packages/{package_dir.name}/profile.yaml}}
  \\item manifest: \\path{{{manifest_rel_report}}}
  \\item normalized replay log: \\path{{{observed_log_rel_report}}}
\\end{{itemize}}

\\section{{Adopted coefficients}}
\\begin{{longtable}}{{p{{0.48\\linewidth}}p{{0.22\\linewidth}}}}
\\toprule
項目 & 値 \\\\
\\midrule
\\endhead
panel gain & {pv.panel_gain:.6f} \\\\
tcell gain [C/(W/m^2)] & {pv.tcell_gain_c_per_wm2:.6f} \\\\
soc0 & {batt.soc0:.6f} \\\\
$E_{{nom}}$ [Wh] & {batt.e_nom_wh:.3f} \\\\
$Q_{{nom}}$ [Ah] & {batt.e_nom_wh / BATTERY_NOMINAL_VOLTAGE_V:.6f} \\\\
$k_{{Rint}}$ & {batt.rint_scale:.6f} \\\\
$R_{{line}}$ [ohm] & {batt.r_line_ohm:.6f} \\\\
$R_{{p}}$ [ohm] & {float(battery_dynamic_fit.get('r_polarization_ohm', 0.0)):.6f} \\\\
$\\tau_{{p}}$ [s] & {float(battery_dynamic_fit.get('tau_sec', 60.0)):.3f} \\\\
$\\eta_{{charge}}$ & {batt.eta_charge:.6f} \\\\
CdA & {mot.cda:.6f} \\\\
Crr & {mot.crr:.6f} \\\\
$P_{{aux}}$ [W] & {mot.p_aux_w:.3f} \\\\
grade scale & {mot.grade_scale:.6f} \\\\
drive efficiency scale & {mot.drive_eff_scale:.6f} \\\\
headwind gain & {mot.headwind_gain:.6f} \\\\
\\bottomrule
\\end{{longtable}}

\\section{{Validation}}
Unprefixed values are vehicle-model validation conditioned on measured array
power. The end-to-end values use weather and the PV model. This separation
prevents irradiance forecast error from being fitted as vehicle resistance.

\\begin{{longtable}}{{p{{0.48\\linewidth}}p{{0.22\\linewidth}}}}
\\toprule
指標 & 値 \\\\
\\midrule
\\endhead
power RMSE (clean) [W] & {float(metrics.get('power_rmse_clean_w', float('nan'))):.3f} \\\\
voltage RMSE (clean) [V] & {float(metrics.get('voltage_rmse_clean_v', float('nan'))):.3f} \\\\
final SoC prediction [-] & {float(metrics.get('final_soc_pred', float('nan'))):.6f} \\\\
terminal SoC observed [-] & {float(metrics.get('retire_anchor_soc_obs', float('nan'))):.6f} \\\\
terminal SoC predicted [-] & {float(metrics.get('retire_anchor_soc_pred', float('nan'))):.6f} \\\\
terminal SoC error [-] & {float(metrics.get('retire_anchor_soc_error', float('nan'))):.6f} \\\\
end-to-end power RMSE [W] & {float(metrics.get('end_to_end_power_rmse_clean_w', float('nan'))):.3f} \\\\
end-to-end voltage RMSE [V] & {float(metrics.get('end_to_end_voltage_rmse_clean_v', float('nan'))):.3f} \\\\
end-to-end final SoC [-] & {float(metrics.get('end_to_end_final_soc_pred', float('nan'))):.6f} \\\\
\\bottomrule
\\end{{longtable}}

\\section{{Terminal anchor}}
\\begin{{longtable}}{{p{{0.48\\linewidth}}p{{0.32\\linewidth}}}}
\\toprule
項目 & 値 \\\\
\\midrule
\\endhead
anchor distance [km] & {float(terminal_anchor.get('s_km', float('nan'))):.3f} \\\\
anchor time UTC & \\path{{{str(terminal_anchor.get('time_utc', ''))}}} \\\\
anchor voltage [V] & {float(terminal_anchor.get('voltage_v', float('nan'))):.3f} \\\\
anchor current [A] & {float(terminal_anchor.get('current_a', float('nan'))):.3f} \\\\
anchor temperature [C] & {float(terminal_anchor.get('temp_c', float('nan'))):.3f} \\\\
anchor SoC target [-] & {float(terminal_anchor.get('soc_target', float('nan'))):.6f} \\\\
\\bottomrule
\\end{{longtable}}

\\section{{Fit plan}}
\\begin{{itemize}}
  \\item quality: {str(fit_plan.get('quality', ''))}
  \\item battery restart count: {fit_plan.get('battery_restart_count', '')}
  \\item battery maxiter: {fit_plan.get('battery_maxiter', '')}
  \\item motion restart count: {fit_plan.get('motion_restart_count', '')}
  \\item motion maxiter: {fit_plan.get('motion_maxiter', '')}
  \\item joint restart count: {fit_plan.get('joint_restart_count', '')}
  \\item joint random start count: {fit_plan.get('joint_random_start_count', '')}
  \\item joint local topk: {fit_plan.get('joint_local_topk', '')}
  \\item joint maxiter: {fit_plan.get('joint_maxiter', '')}
  \\item fit stride: {fit_plan.get('fit_stride', '')}
  \\item allow map-shape fit: {fit_plan.get('allow_map_shape_fit', '')}
  \\item post-refine enabled: {fit_plan.get('post_refine_enabled', '')}
\\end{{itemize}}

\\section{{Stage anchors}}
\\begin{{itemize}}
  \\item stage anchor count: {len(stage_anchors)}
""" + (
        ("\n" + "\n".join(
            f"  \\item anchor {idx:02d}: time=\\path{{{str(anchor.get('time_utc', ''))}}}, s={float(anchor.get('s_km', float('nan'))):.3f} km, V={float(anchor.get('voltage_v', float('nan'))):.3f} V, I={float(anchor.get('current_a', float('nan'))):.3f} A, SoC={float(anchor.get('soc_target', float('nan'))):.6f}, dwell={float(anchor.get('dwell_sec', float('nan'))):.1f} s"
            for idx, anchor in enumerate(stage_anchors, start=1)
        ))
        if stage_anchors
        else "\n  \\item (none)"
    ) + f"""
\\end{{itemize}}

\\section{{Day metrics}}
\\begin{{longtable}}{{p{{0.10\\linewidth}}p{{0.16\\linewidth}}p{{0.16\\linewidth}}p{{0.16\\linewidth}}p{{0.16\\linewidth}}p{{0.10\\linewidth}}}}
\\toprule
day & dist end [km] & final SoC & power RMSE [W] & voltage RMSE [V] & excl. power \\\\
\\midrule
\\endhead
""" + "\n".join(
        f"{int(row.get('day', -1))} & {float(row.get('distance_end_km', float('nan'))):.1f} & {float(row.get('final_soc_pred', float('nan'))):.4f} & {float(row.get('power_rmse_clean_w', float('nan'))):.2f} & {float(row.get('voltage_rmse_clean_v', float('nan'))):.3f} & {int(row.get('excluded_power_points', 0))} \\\\"
        for row in day_metrics
    ) + f"""
\\bottomrule
\\end{{longtable}}

\\section{{Evidence bundle}}
\\begin{{itemize}}
""" + "\n".join(
        f"  \\item {key}: \\path{{{value}}}" for key, value in evidence_rows if value
    ) + (
        ("\n" + "\n".join(f"  \\item explicit {key}: \\path{{{value}}}" for key, value in explicit_grounded_assets.items()))
        if explicit_grounded_assets
        else ""
    ) + (
        ("\n" + "\n".join(f"  \\item external document: \\path{{{value}}}" for value in external_documents))
        if external_documents
        else ""
    ) + f"""
\\end{{itemize}}

\\section{{Active maps}}
\\begin{{itemize}}
""" + "\n".join(f"  \\item {key}: \\path{{{value}}}" for key, value in rel_maps.items()) + f"""
\\end{{itemize}}

\\section{{Grounded map provenance}}
\\begin{{itemize}}
  \\item grounded map summary yaml: \\path{{{grounded_yaml}}}
\\end{{itemize}}

\\section{{Post refinement}}
\\begin{{longtable}}{{p{{0.48\\linewidth}}p{{0.22\\linewidth}}}}
\\toprule
項目 & 値 \\\\
\\midrule
\\endhead
accepted & {post_refine.accepted} \\\\
panel gain factor & {post_refine.panel_gain_factor:.5f} \\\\
CdA factor & {post_refine.cda_factor:.5f} \\\\
Crr factor & {post_refine.crr_factor:.5f} \\\\
drive efficiency factor & {post_refine.drive_eff_factor:.5f} \\\\
headwind factor & {post_refine.headwind_gain_factor:.5f} \\\\
$E_{{nom}}$ factor & {post_refine.e_nom_factor:.5f} \\\\
$R_{{int}}$ factor & {post_refine.rint_factor:.5f} \\\\
\\bottomrule
\\end{{longtable}}

\\section{{Outputs}}
summary yaml は \\path{{{summary_rel_report}}}、
current maps and coefficients は \\path{{{current_maps_rel_report}}} に保存した。

\\end{{document}}
"""
    tex_path.write_text(textwrap.dedent(tex).strip() + "\n", encoding="utf-8", newline="\n")
    compile_tex(tex_path)
    return md_path, pdf_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--manifest")
    ap.add_argument(
        "--quality",
        choices=sorted(FIT_QUALITY_PRESETS.keys()),
        default=None,
        help="Override identification.fit_quality; omit to use the profile/manifest YAML value.",
    )
    ap.add_argument("--output-tag", help="Override identification.output_tag for versioned artifacts.")
    ap.add_argument("--allow-map-shape-fit", action="store_true")
    ap.add_argument("--skip-map-shape-fit", action="store_true")
    ap.add_argument(
        "--rebuild-grounded-base-maps",
        action="store_true",
        help="Rebuild product/theory grounded maps before fitting instead of reusing manifest assets.",
    )
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()

    profile_yaml = resolve_relative(ROOT, args.profile)
    package_dir = profile_yaml.parent
    stage(f"loading profile: {profile_yaml}")
    profile_cfg = load_profile_yaml(profile_yaml)
    manifest_path, manifest = load_manifest(package_dir, args.manifest)
    manifest_context = resolve_manifest_context(package_dir, manifest)
    inputs = manifest_context["inputs"]
    options = dict(manifest_context["options"])
    identification_cfg = profile_cfg.get("identification", {}) or {}
    for key in (
        "fit_quality",
        "rebuild_grounded_base_maps",
        "use_grounded_base_maps",
        "allow_map_shape_fit",
        "post_refine_enabled",
        "sensor_filter",
        "battery_restart_count",
        "battery_maxiter",
        "motion_restart_count",
        "motion_maxiter",
        "joint_restart_count",
        "joint_random_start_count",
        "joint_local_topk",
        "joint_maxiter",
        "fit_stride",
    ):
        if key in identification_cfg:
            options[key] = identification_cfg[key]
    fit_plan = resolve_fit_plan(options, quality=args.quality)
    output_layout = resolve_identification_output_layout(
        package_dir,
        profile_cfg,
        output_tag_override=args.output_tag,
    )
    run_output_dir = Path(output_layout["run_root"])
    report_output_dir = Path(output_layout["report_root"])

    if args.manifest_only:
        payload = {
            "profile_yaml": relpath_from(ROOT, profile_yaml),
            "manifest_yaml": relpath_from(ROOT, manifest_path),
            "actual_event_yaml": relpath_from(package_dir, manifest_context.get("actual_event_path")),
            "counterfactual_event_yaml": relpath_from(package_dir, manifest_context.get("counterfactual_event_path")),
            "terminal_anchor_yaml": relpath_from(package_dir, manifest_context.get("terminal_anchor_path")),
            "grounded_map_summary_yaml": relpath_from(package_dir, manifest_context.get("grounded_summary_path")),
            "source_inventory_json": relpath_from(package_dir, manifest_context.get("source_inventory_path")),
            "notes_markdown": relpath_from(package_dir, manifest_context.get("notes_markdown_path")),
            "explicit_grounded_assets": {
                key: relpath_from(package_dir, path)
                for key, path in manifest_context.get("explicit_grounded_assets", {}).items()
            },
            "external_documents": list(manifest_context.get("external_documents", [])),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    base_model = build_model_from_profile_cfg(profile_cfg, profile_yaml)
    source_map_assets = build_source_map_assets(profile_cfg, profile_yaml)
    grounded_map_summary: Dict[str, object] = dict(manifest_context.get("grounded_summary_payload", {}) or {})
    explicit_grounded_assets = manifest_context.get("explicit_grounded_assets", {})
    rebuild_grounded = bool(
        args.rebuild_grounded_base_maps
        or options.get("rebuild_grounded_base_maps", False)
    )
    if rebuild_grounded:
        stage("rebuilding grounded base maps from declared product/test evidence")
        source_map_assets, grounded_map_summary = build_grounded_map_assets(
            profile_cfg,
            Path(output_layout["grounded_maps"]),
            pv_area_m2=float((profile_cfg.get("model", {}) or {}).get("pv_area", 6.0)),
            base_dir=package_dir,
        )
        grounded_summary_file = Path(str(grounded_map_summary.get("summary_yaml", "") or "")).resolve()
        grounded_map_summary["summary_yaml"] = relpath_from(package_dir, grounded_summary_file)
        evidence_summary_path = manifest_context.get("grounded_summary_path")
        if evidence_summary_path is not None and not str(output_layout["tag"]):
            payload = dict(grounded_map_summary)
            payload.pop("summary_yaml", None)
            with Path(evidence_summary_path).open("w", encoding="utf-8", newline="\n") as f:
                yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
            manifest_context["grounded_summary_payload"] = payload
        base_model = build_model_from_map_assets(base_model, source_map_assets)
        ocv_df = pd.read_csv(source_map_assets["ocv_soc_map"])
    elif explicit_grounded_assets:
        stage("using grounded base maps declared in manifest")
        source_map_assets = explicit_grounded_assets
        base_model = build_model_from_map_assets(base_model, source_map_assets)
        ocv_df = pd.read_csv(source_map_assets["ocv_soc_map"])
    elif bool(options.get("use_grounded_base_maps", False)):
        stage("building grounded base maps")
        source_map_assets, grounded_map_summary = build_grounded_map_assets(
            profile_cfg,
            Path(output_layout["grounded_maps"]),
            pv_area_m2=float((profile_cfg.get("model", {}) or {}).get("pv_area", 6.0)),
            base_dir=package_dir,
        )
        grounded_summary_file = Path(str(grounded_map_summary.get("summary_yaml", "") or "")).resolve()
        grounded_map_summary["summary_yaml"] = relpath_from(package_dir, grounded_summary_file)
        base_model = build_model_from_map_assets(base_model, source_map_assets)
        ocv_df = pd.read_csv(source_map_assets["ocv_soc_map"])
    else:
        ocv_df = load_ocv_df(profile_cfg, profile_yaml)

    base_model = neutralize_identification_scalars(base_model)

    raw_log = str(inputs.get("normalized_replay_log_csv", "data/identification/raw/observed_replay_log.csv") or "").strip()
    observed_log_csv = resolve_relative(package_dir, raw_log)
    stage(f"loading observed replay log: {observed_log_csv}")
    logs = normalize_generic_log(
        observed_log_csv,
        actual_event_payload=manifest_context.get("actual_event_payload", {}),
        base_model=base_model,
        options=fit_plan,
    )
    terminal_anchor_km = float(options.get("terminal_anchor_km", logs["s_km"].dropna().iloc[-1] if logs["s_km"].dropna().size else 0.0))
    terminal_anchor = build_terminal_anchor(logs, ocv_df, base_model, terminal_anchor_km)
    terminal_anchor.update(manifest_context.get("terminal_anchor_override", {}))
    stage_anchors = build_stage_anchors(logs, ocv_df, base_model)

    stage("fitting PV scalars")
    pv_fit = fit_pv_parameters(logs, base_model)
    logs = attach_archive_pv_model(logs, base_model, pv_fit)
    fit_df = resample_for_fit(logs)
    vehicle_fit_df = condition_vehicle_fit_on_measured_pv(fit_df)
    stage("fitting battery parameters")
    batt_stage = fit_battery_parameters(
        fit_df,
        ocv_df,
        base_model,
        terminal_anchor=terminal_anchor,
        stage_anchors=stage_anchors,
        restart_count=int(fit_plan["battery_restart_count"]),
        maxiter=int(fit_plan["battery_maxiter"]),
        fit_stride=int(fit_plan.get("fit_stride", 1)),
    )
    stage("fitting motion parameters")
    mot_stage = fit_motion_parameters(
        vehicle_fit_df,
        base_model,
        restart_count=int(fit_plan["motion_restart_count"]),
        maxiter=int(fit_plan["motion_maxiter"]),
        fit_stride=int(fit_plan.get("fit_stride", 1)),
    )
    stage("running joint battery-motion refinement")
    batt_fit, mot_fit, _ = joint_refine_parameters(
        vehicle_fit_df,
        ocv_df,
        base_model,
        batt_stage,
        mot_stage,
        terminal_anchor=terminal_anchor,
        stage_anchors=stage_anchors,
        restart_count=int(fit_plan["joint_restart_count"]),
        random_start_count=int(fit_plan["joint_random_start_count"]),
        local_topk=int(fit_plan["joint_local_topk"]),
        maxiter=int(fit_plan["joint_maxiter"]),
        fit_stride=int(fit_plan.get("fit_stride", 1)),
    )
    logs["headwind_effective_ms"] = logs["headwind_archive_ms"] * float(mot_fit.headwind_gain)
    end_to_end_replay_df = joint_replay(logs, ocv_df, base_model, batt_fit, mot_fit)
    vehicle_logs = condition_vehicle_fit_on_measured_pv(logs)
    replay_df = joint_replay(vehicle_logs, ocv_df, base_model, batt_fit, mot_fit)
    battery_conditioned_replay_df = joint_replay(
        vehicle_logs,
        ocv_df,
        base_model,
        batt_fit,
        mot_fit,
        battery_source="observed",
    )
    metrics = metrics_from_replay(replay_df)
    metrics.update(
        terminal_metrics(
            replay_df,
            ocv_df,
            base_model,
            batt_fit,
            terminal_anchor_km,
            terminal_anchor=terminal_anchor,
        )
    )
    battery_conditional_metrics = metrics_from_replay(battery_conditioned_replay_df)
    battery_conditional_metrics.update(
        terminal_metrics(
            battery_conditioned_replay_df,
            ocv_df,
            base_model,
            batt_fit,
            terminal_anchor_km,
            terminal_anchor=terminal_anchor,
        )
    )
    metrics = add_battery_conditional_metrics(metrics, battery_conditional_metrics)
    end_to_end_metrics = metrics_from_replay(end_to_end_replay_df)
    end_to_end_metrics.update(
        terminal_metrics(
            end_to_end_replay_df,
            ocv_df,
            base_model,
            batt_fit,
            terminal_anchor_km,
            terminal_anchor=terminal_anchor,
        )
    )
    metrics = add_end_to_end_metrics(metrics, end_to_end_metrics)

    allow_map_shape_fit = bool(fit_plan.get("allow_map_shape_fit", bool(options.get("allow_map_shape_fit", True))))
    if args.allow_map_shape_fit:
        allow_map_shape_fit = True
    if args.skip_map_shape_fit:
        allow_map_shape_fit = False

    map_shape_fit: Dict[str, object] = {}
    adopted_map_assets = source_map_assets
    adopted_model = base_model
    base_cycle_pv_fit = pv_fit
    base_cycle_batt_fit = batt_fit
    base_cycle_mot_fit = mot_fit
    base_cycle_logs = logs
    base_cycle_replay_df = replay_df
    base_cycle_battery_conditioned_replay_df = battery_conditioned_replay_df
    base_cycle_end_to_end_replay_df = end_to_end_replay_df
    base_cycle_metrics = dict(metrics)
    base_cycle_ocv_df = ocv_df
    base_cycle_stage_anchors = stage_anchors
    if allow_map_shape_fit:
        stage("fitting local map-shape corrections")
        map_shape_fit = fit_map_shapes(
            logs,
            vehicle_fit_df,
            battery_conditioned_replay_df,
            base_model,
            pv_fit,
            batt_fit,
            mot_fit,
            ocv_df,
        )
        adopted_map_assets = write_scaled_maps(
            source_map_assets,
            Path(output_layout["adopted_maps"]),
            shape_fits=map_shape_fit,
        )
        adopted_model = build_model_from_map_assets(base_model, adopted_map_assets)
        adopted_ocv_df = pd.read_csv(adopted_map_assets["ocv_soc_map"])
        adopted_stage_anchors = build_stage_anchors(logs, adopted_ocv_df, adopted_model)
        stage("refitting scalars on adopted maps")
        pv_fit = fit_pv_parameters(logs, adopted_model)
        logs = attach_archive_pv_model(logs, adopted_model, pv_fit)
        fit_df = resample_for_fit(logs)
        vehicle_fit_df = condition_vehicle_fit_on_measured_pv(fit_df)
        batt_stage = fit_battery_parameters(
            fit_df,
            adopted_ocv_df,
            adopted_model,
            terminal_anchor=terminal_anchor,
            stage_anchors=adopted_stage_anchors,
            restart_count=int(fit_plan["battery_restart_count"]),
            maxiter=int(fit_plan["battery_maxiter"]),
            fit_stride=int(fit_plan.get("fit_stride", 1)),
        )
        mot_stage = fit_motion_parameters(
            vehicle_fit_df,
            adopted_model,
            restart_count=int(fit_plan["motion_restart_count"]),
            maxiter=int(fit_plan["motion_maxiter"]),
            fit_stride=int(fit_plan.get("fit_stride", 1)),
        )
        stage("running joint refinement on adopted maps")
        batt_fit, mot_fit, _ = joint_refine_parameters(
            vehicle_fit_df,
            adopted_ocv_df,
            adopted_model,
            batt_stage,
            mot_stage,
            terminal_anchor=terminal_anchor,
            stage_anchors=adopted_stage_anchors,
            restart_count=int(fit_plan["joint_restart_count"]),
            random_start_count=int(fit_plan["joint_random_start_count"]),
            local_topk=int(fit_plan["joint_local_topk"]),
            maxiter=int(fit_plan["joint_maxiter"]),
            fit_stride=int(fit_plan.get("fit_stride", 1)),
        )
        logs["headwind_effective_ms"] = logs["headwind_archive_ms"] * float(mot_fit.headwind_gain)
        end_to_end_replay_df = joint_replay(logs, adopted_ocv_df, adopted_model, batt_fit, mot_fit)
        vehicle_logs = condition_vehicle_fit_on_measured_pv(logs)
        replay_df = joint_replay(vehicle_logs, adopted_ocv_df, adopted_model, batt_fit, mot_fit)
        battery_conditioned_replay_df = joint_replay(
            vehicle_logs,
            adopted_ocv_df,
            adopted_model,
            batt_fit,
            mot_fit,
            battery_source="observed",
        )
        metrics = metrics_from_replay(replay_df)
        metrics.update(
            terminal_metrics(
                replay_df,
                adopted_ocv_df,
                adopted_model,
                batt_fit,
                terminal_anchor_km,
                terminal_anchor=terminal_anchor,
            )
        )
        battery_conditional_metrics = metrics_from_replay(battery_conditioned_replay_df)
        battery_conditional_metrics.update(
            terminal_metrics(
                battery_conditioned_replay_df,
                adopted_ocv_df,
                adopted_model,
                batt_fit,
                terminal_anchor_km,
                terminal_anchor=terminal_anchor,
            )
        )
        metrics = add_battery_conditional_metrics(metrics, battery_conditional_metrics)
        end_to_end_metrics = metrics_from_replay(end_to_end_replay_df)
        end_to_end_metrics.update(
            terminal_metrics(
                end_to_end_replay_df,
                adopted_ocv_df,
                adopted_model,
                batt_fit,
                terminal_anchor_km,
                terminal_anchor=terminal_anchor,
            )
        )
        metrics = add_end_to_end_metrics(metrics, end_to_end_metrics)
        adopted_score = identification_selection_score(metrics)
        baseline_score = identification_selection_score(base_cycle_metrics)
        if not np.isfinite(adopted_score) or adopted_score > baseline_score + 1.0e-6:
            stage(
                f"rejecting adopted map set because replay score worsened: adopted={adopted_score:.3f} baseline={baseline_score:.3f}"
            )
            adopted_map_assets = source_map_assets
            adopted_model = base_model
            pv_fit = base_cycle_pv_fit
            batt_fit = base_cycle_batt_fit
            mot_fit = base_cycle_mot_fit
            logs = base_cycle_logs
            replay_df = base_cycle_replay_df
            battery_conditioned_replay_df = base_cycle_battery_conditioned_replay_df
            end_to_end_replay_df = base_cycle_end_to_end_replay_df
            metrics = dict(base_cycle_metrics)
            ocv_df = base_cycle_ocv_df
            stage_anchors = base_cycle_stage_anchors
            if isinstance(map_shape_fit, dict):
                map_shape_fit["adoption_status"] = "rejected"
                map_shape_fit["baseline_score"] = baseline_score
                map_shape_fit["adopted_score"] = adopted_score
        else:
            ocv_df = adopted_ocv_df
            stage_anchors = adopted_stage_anchors
            if isinstance(map_shape_fit, dict):
                map_shape_fit["adoption_status"] = "accepted"
                map_shape_fit["baseline_score"] = baseline_score
                map_shape_fit["adopted_score"] = adopted_score

    stage("fitting battery 1-RC polarization branch")
    battery_dynamic_fit = fit_battery_polarization(battery_conditioned_replay_df)
    replay_df = apply_battery_polarization(
        replay_df,
        battery_dynamic_fit,
        current_column="battery_current_a_pred",
    )
    battery_conditioned_replay_df = apply_battery_polarization(
        battery_conditioned_replay_df,
        battery_dynamic_fit,
        current_column="battery_current_a_obs",
    )
    end_to_end_replay_df = apply_battery_polarization(
        end_to_end_replay_df,
        battery_dynamic_fit,
        current_column="battery_current_a_pred",
    )
    metrics = metrics_from_replay(replay_df)
    metrics.update(
        terminal_metrics(
            replay_df,
            ocv_df,
            adopted_model,
            batt_fit,
            terminal_anchor_km,
            terminal_anchor=terminal_anchor,
        )
    )
    battery_conditional_metrics = metrics_from_replay(battery_conditioned_replay_df)
    battery_conditional_metrics.update(
        terminal_metrics(
            battery_conditioned_replay_df,
            ocv_df,
            adopted_model,
            batt_fit,
            terminal_anchor_km,
            terminal_anchor=terminal_anchor,
        )
    )
    metrics = add_battery_conditional_metrics(metrics, battery_conditional_metrics)
    end_to_end_metrics = metrics_from_replay(end_to_end_replay_df)
    end_to_end_metrics.update(
        terminal_metrics(
            end_to_end_replay_df,
            ocv_df,
            adopted_model,
            batt_fit,
            terminal_anchor_km,
            terminal_anchor=terminal_anchor,
        )
    )
    metrics = add_end_to_end_metrics(metrics, end_to_end_metrics)
    metrics["battery_polarization_r_ohm"] = float(battery_dynamic_fit.get("r_polarization_ohm", 0.0))
    metrics["battery_polarization_tau_sec"] = float(battery_dynamic_fit.get("tau_sec", 60.0))

    dcir_indices, dcir_observed_ohm = dcir_observations(logs)
    metrics["dcir_observation_count"] = int(len(dcir_indices))
    metrics["dcir_observed_median_ohm"] = (
        float(np.nanmedian(dcir_observed_ohm)) if len(dcir_observed_ohm) else float("nan")
    )
    metrics["dcir_observed_q10_ohm"] = (
        float(np.nanquantile(dcir_observed_ohm, 0.10)) if len(dcir_observed_ohm) else float("nan")
    )
    metrics["dcir_observed_q90_ohm"] = (
        float(np.nanquantile(dcir_observed_ohm, 0.90)) if len(dcir_observed_ohm) else float("nan")
    )
    metrics["dcir_fitted_25c_mid_soc_ohm"] = float(
        batt_fit.rint_scale * adopted_model.R_int(25.0, 0.50) + batt_fit.r_line_ohm
    )
    metrics["dcir_fitted_5s_with_polarization_ohm"] = float(
        metrics["dcir_fitted_25c_mid_soc_ohm"]
        + float(battery_dynamic_fit.get("r_polarization_ohm", 0.0))
        * (1.0 - math.exp(-5.0 / max(float(battery_dynamic_fit.get("tau_sec", 60.0)), 1.0e-6)))
    )

    if bool(fit_plan.get("post_refine_enabled", False)):
        stage("skipping legacy post-refinement because it mixes forecast-PV error into vehicle coefficients")
    else:
        stage("skipping post-refinement scalar sweep for current fit quality preset")
    post_refine = PostRefineResult(
        panel_gain_factor=1.0,
        cda_factor=1.0,
        crr_factor=1.0,
        drive_eff_factor=1.0,
        headwind_gain_factor=1.0,
        e_nom_factor=1.0,
        rint_factor=1.0,
        objective=float("nan"),
        accepted=False,
        power_rmse_clean_w=float(metrics.get("power_rmse_clean_w", float("nan"))),
        voltage_rmse_clean_v=float(metrics.get("voltage_rmse_clean_v", float("nan"))),
        retire_anchor_soc_error=float(metrics.get("retire_anchor_soc_error", float("nan"))),
        retire_anchor_voltage_error_v=float(
            float(metrics.get("retire_anchor_voltage_pred_v", float("nan")))
            - float(metrics.get("retire_anchor_voltage_obs_v", float("nan")))
        ),
    )

    replay_out = run_output_dir / "replay_validation.csv"
    replay_battery_conditioned_out = run_output_dir / "replay_validation_battery_conditioned.csv"
    replay_end_to_end_out = run_output_dir / "replay_validation_end_to_end.csv"
    ensure_dir(replay_out.parent)
    write_replay_csv(replay_df, replay_out)
    write_replay_csv(battery_conditioned_replay_df, replay_battery_conditioned_out)
    write_replay_csv(end_to_end_replay_df, replay_end_to_end_out)
    day_metrics = replay_day_metrics(replay_df)

    stage("writing profile, summary, and report")
    update_profile(
        profile_yaml,
        profile_cfg,
        adopted_map_assets,
        pv_fit,
        batt_fit,
        mot_fit,
        observed_log_csv,
        battery_dynamic_fit=battery_dynamic_fit,
    )
    synced_fullsim_yaml = None
    if bool(identification_cfg.get("sync_canonical_fullsim_profile", not str(output_layout["tag"]))):
        synced_fullsim_yaml = sync_canonical_fullsim_profile(
            package_dir,
            map_assets=adopted_map_assets,
            pv=pv_fit,
            batt=batt_fit,
            mot=mot_fit,
            battery_dynamic_fit=battery_dynamic_fit,
            observed_log_csv=observed_log_csv,
        )
    if synced_fullsim_yaml is not None:
        stage(f"synchronized canonical fullsim profile: {relpath_from(package_dir, synced_fullsim_yaml)}")
    summary_yaml = write_generic_summary(
        package_dir,
        manifest_path,
        profile_yaml,
        adopted_map_assets,
        pv_fit,
        batt_fit,
        mot_fit,
        metrics,
        terminal_anchor,
        stage_anchors,
        map_shape_fit,
        post_refine,
        day_metrics,
        battery_dynamic_fit=battery_dynamic_fit,
        fit_plan=fit_plan,
        manifest_context=manifest_context,
        output_dir=run_output_dir,
        replay_csv=replay_out,
        battery_conditioned_replay_csv=replay_battery_conditioned_out,
        end_to_end_replay_csv=replay_end_to_end_out,
    )
    current_md = write_current_maps_and_coefficients(
        package_dir,
        profile_yaml,
        adopted_map_assets,
        pv_fit,
        batt_fit,
        mot_fit,
        metrics,
        grounded_map_summary=grounded_map_summary,
        post_refine=post_refine,
        output_path=report_output_dir / "current_maps_and_coefficients.md",
        terminal_consistency_path=run_output_dir / "terminal_soc_consistency.yaml",
        fit_summary_path=summary_yaml,
        report_path=report_output_dir / f"{package_dir.name}_generic_identification_report.pdf",
    )
    report_md, report_pdf = write_generic_report(
        package_dir,
        profile_yaml,
        manifest_path,
        summary_yaml,
        observed_log_csv,
        pv_fit,
        batt_fit,
        mot_fit,
        metrics,
        post_refine,
        adopted_map_assets,
        terminal_anchor=terminal_anchor,
        stage_anchors=stage_anchors,
        day_metrics=day_metrics,
        battery_dynamic_fit=battery_dynamic_fit,
        fit_plan=fit_plan,
        grounded_map_summary=grounded_map_summary,
        manifest_context=manifest_context,
        report_dir=report_output_dir,
        current_maps_path=current_md,
    )

    payload = {
        "profile_yaml": str(profile_yaml),
        "manifest_yaml": str(manifest_path),
        "summary_yaml": str(summary_yaml),
        "current_maps_md": str(current_md),
        "replay_validation_csv": str(replay_out),
        "replay_validation_battery_conditioned_csv": str(replay_battery_conditioned_out),
        "replay_validation_end_to_end_csv": str(replay_end_to_end_out),
        "report_md": str(report_md),
        "report_pdf": str(report_pdf),
    }
    stage("completed")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
