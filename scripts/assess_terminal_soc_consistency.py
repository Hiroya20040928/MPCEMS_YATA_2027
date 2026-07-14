#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_bwsc2025_fitted_package import (
    infer_soc_from_loaded_state,
    robust_segment_anchor_soc,
)
from scripts.run_vehicle_identification import (
    build_model_from_profile_cfg,
    resolve_identification_output_layout,
)


def resolve(base: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    root_candidate = (ROOT / path).resolve()
    if root_candidate.exists() or (path.parts and path.parts[0] == "project_packages"):
        return root_candidate
    return (base / path).resolve()


def summarize_channels(values: Iterable[float], max_spread: float) -> dict[str, float | bool]:
    finite = np.asarray([float(value) for value in values if np.isfinite(value)], dtype=float)
    if finite.size == 0:
        return {
            "evidence_interval_min": math.nan,
            "evidence_interval_max": math.nan,
            "unweighted_central_estimate": math.nan,
            "spread_percentage_points": math.nan,
            "high_precision_gate_pass": False,
        }
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    return {
        "evidence_interval_min": lo,
        "evidence_interval_max": hi,
        "unweighted_central_estimate": float(np.mean(finite)),
        "spread_percentage_points": float(100.0 * (hi - lo)),
        "high_precision_gate_pass": bool((hi - lo) <= float(max_spread)),
    }


def random_effects_fusion(values: Iterable[float], sigmas: Iterable[float]) -> dict[str, float | int]:
    pairs = [
        (float(value), max(float(sigma), 1.0e-6))
        for value, sigma in zip(values, sigmas)
        if np.isfinite(value) and np.isfinite(sigma) and float(sigma) > 0.0
    ]
    if not pairs:
        return {
            "fusion_channel_count": 0,
            "random_effects_soc": math.nan,
            "random_effects_standard_error": math.nan,
            "random_effects_ci95_min": math.nan,
            "random_effects_ci95_max": math.nan,
            "between_channel_variance_tau2": math.nan,
            "heterogeneity_q": math.nan,
            "heterogeneity_i2_pct": math.nan,
        }
    estimates = np.asarray([pair[0] for pair in pairs], dtype=float)
    variances = np.square(np.asarray([pair[1] for pair in pairs], dtype=float))
    fixed_weights = 1.0 / variances
    fixed_mean = float(np.sum(fixed_weights * estimates) / np.sum(fixed_weights))
    q_value = float(np.sum(fixed_weights * np.square(estimates - fixed_mean)))
    degrees_freedom = max(len(estimates) - 1, 0)
    c_value = float(np.sum(fixed_weights) - np.sum(np.square(fixed_weights)) / np.sum(fixed_weights))
    tau2 = float(max(0.0, (q_value - degrees_freedom) / c_value)) if c_value > 0.0 else 0.0
    random_weights = 1.0 / (variances + tau2)
    fused_soc = float(np.sum(random_weights * estimates) / np.sum(random_weights))
    standard_error = float(math.sqrt(1.0 / np.sum(random_weights)))
    i2_pct = float(100.0 * max(0.0, (q_value - degrees_freedom) / q_value)) if q_value > 0.0 else 0.0
    return {
        "fusion_channel_count": int(len(estimates)),
        "random_effects_soc": fused_soc,
        "random_effects_standard_error": standard_error,
        "random_effects_ci95_min": float(max(0.0, fused_soc - 1.96 * standard_error)),
        "random_effects_ci95_max": float(min(1.0, fused_soc + 1.96 * standard_error)),
        "between_channel_variance_tau2": tau2,
        "heterogeneity_q": q_value,
        "heterogeneity_i2_pct": i2_pct,
    }


def terminal_loaded_state_soc(
    frame: pd.DataFrame,
    model,
    ocv_df: pd.DataFrame,
    terminal_km: float,
) -> tuple[float, dict[str, float | int | str]]:
    distance = pd.to_numeric(frame["s_km"], errors="coerce")
    voltage = pd.to_numeric(frame["battery_voltage_v"], errors="coerce")
    current = pd.to_numeric(frame["battery_current_a"], errors="coerce")
    temp = pd.to_numeric(frame["Tamb_archive_C"], errors="coerce")
    valid = distance.notna() & voltage.notna() & current.notna() & temp.notna() & (voltage >= 20.0)
    window = frame.loc[valid & ((distance - float(terminal_km)).abs() <= 1.5)].tail(6)
    if window.empty:
        window = frame.loc[valid].tail(6)
    estimates = [
        infer_soc_from_loaded_state(
            float(row.battery_voltage_v),
            float(row.battery_current_a),
            float(row.Tamb_archive_C),
            ocv_df,
            model,
            rint_scale=float(model.p.rint_scale),
            r_line_ohm=float(model.p.r_line_ohm),
        )
        for row in window.itertuples(index=False)
    ]
    value = float(np.nanmedian(np.asarray(estimates, dtype=float)))
    observation = {
        "sample_count": int(len(window)),
        "time_utc": str(window["time_utc"].iloc[-1]) if len(window) else "",
        "distance_km": float(pd.to_numeric(window["s_km"], errors="coerce").median()),
        "voltage_v": float(pd.to_numeric(window["battery_voltage_v"], errors="coerce").median()),
        "current_a": float(pd.to_numeric(window["battery_current_a"], errors="coerce").median()),
        "temperature_c": float(pd.to_numeric(window["Tamb_archive_C"], errors="coerce").median()),
    }
    return value, observation


def day_net_energy_soc(
    frame: pd.DataFrame,
    model,
    ocv_df: pd.DataFrame,
    day: int,
) -> tuple[float, float, float]:
    day_values = pd.to_numeric(frame["day"], errors="coerce")
    work = frame.loc[day_values == int(day)].reset_index(drop=True)
    if work.empty:
        return math.nan, math.nan, math.nan
    start_soc = robust_segment_anchor_soc(
        work,
        0,
        ocv_df,
        model,
        float(model.p.rint_scale),
        float(model.p.r_line_ohm),
        float(model.p.soc_max),
    )
    power = pd.to_numeric(work["battery_power_w_obs"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    dt = pd.to_numeric(work["dt_sec"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=10.0).to_numpy(dtype=float)
    eta_charge = float(getattr(model.p, "eta_charge", 1.0))
    effective_power = np.where(power < 0.0, eta_charge * power, power)
    signed_net_wh = float(np.sum(effective_power * dt) / 3600.0)
    end_soc = float(np.clip(
        start_soc - signed_net_wh / max(float(model.p.E_nom_Wh), 100.0),
        float(model.p.soc_min),
        float(model.p.soc_max),
    ))
    return start_soc, signed_net_wh, end_soc


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-check independent terminal-SoC evidence channels.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--observed-log")
    parser.add_argument("--terminal-km", type=float, default=2831.0)
    parser.add_argument("--team-remaining-energy-wh", type=float, default=1335.0)
    parser.add_argument("--team-nominal-energy-wh", type=float, default=3011.0)
    parser.add_argument("--voltage-soc-sigma", type=float, default=0.08)
    parser.add_argument("--team-remaining-energy-sigma-wh", type=float, default=200.0)
    parser.add_argument("--team-nominal-energy-sigma-wh", type=float, default=100.0)
    parser.add_argument("--day-integrated-soc-sigma", type=float, default=0.10)
    parser.add_argument("--day", type=int, default=6)
    parser.add_argument("--max-spread", type=float, default=0.05)
    parser.add_argument("--output")
    args = parser.parse_args()

    profile_path = resolve(ROOT, args.profile)
    package_dir = profile_path.parent
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    model = build_model_from_profile_cfg(profile, profile_path)
    observed_raw = args.observed_log or str(
        (profile.get("paths", {}) or {}).get(
            "progress_reference_csv",
            "data/observed/bwsc2025_observed_log_5s.csv",
        )
    )
    observed_path = resolve(package_dir, observed_raw)
    frame = pd.read_csv(observed_path, low_memory=False)
    ocv_path = resolve(package_dir, str((profile.get("paths", {}) or {})["ocv_soc_map"]))
    ocv_df = pd.read_csv(ocv_path)

    voltage_soc, observation = terminal_loaded_state_soc(
        frame,
        model,
        ocv_df,
        args.terminal_km,
    )
    energy_soc = float(args.team_remaining_energy_wh / args.team_nominal_energy_wh)
    energy_soc_sigma = float(
        math.sqrt(
            (args.team_remaining_energy_sigma_wh / args.team_nominal_energy_wh) ** 2
            + (
                args.team_remaining_energy_wh
                * args.team_nominal_energy_sigma_wh
                / (args.team_nominal_energy_wh ** 2)
            ) ** 2
        )
    )
    day_start_soc, day_signed_net_wh, day_end_soc = day_net_energy_soc(
        frame,
        model,
        ocv_df,
        args.day,
    )
    summary = summarize_channels([voltage_soc, energy_soc, day_end_soc], args.max_spread)
    fusion = random_effects_fusion(
        [voltage_soc, energy_soc, day_end_soc],
        [args.voltage_soc_sigma, energy_soc_sigma, args.day_integrated_soc_sigma],
    )
    summary.update(fusion)
    summary.update(
        {
            "profile_yaml": os.path.relpath(profile_path, package_dir).replace("\\", "/"),
            "observed_log_csv": os.path.relpath(observed_path, package_dir).replace("\\", "/"),
            "terminal_distance_km": float(args.terminal_km),
            "voltage_loaded_state_soc": voltage_soc,
            "terminal_observation": observation,
            "team_report_remaining_energy_wh": float(args.team_remaining_energy_wh),
            "team_report_nominal_energy_wh": float(args.team_nominal_energy_wh),
            "team_report_energy_soc": energy_soc,
            "team_report_energy_soc_sigma": energy_soc_sigma,
            "integrated_day": int(args.day),
            "day_start_soc_from_stationary_voltage": day_start_soc,
            "day_signed_net_pack_energy_wh": day_signed_net_wh,
            "day_integrated_end_soc": day_end_soc,
            "positive_power_convention": "battery discharge",
            "channel_estimates": [
                {
                    "name": "loaded_voltage",
                    "soc": voltage_soc,
                    "sigma": float(args.voltage_soc_sigma),
                },
                {
                    "name": "team_remaining_energy",
                    "soc": energy_soc,
                    "sigma": energy_soc_sigma,
                },
                {
                    "name": "day6_signed_energy_integration",
                    "soc": day_end_soc,
                    "sigma": float(args.day_integrated_soc_sigma),
                },
            ],
            "fusion_method": "DerSimonian-Laird method-of-moments random-effects fusion",
            "fusion_caution": (
                "The random-effects center summarizes conflicting channels; it does not override "
                "the evidence-spread high-precision gate."
            ),
            "interpretation": (
                "Independent evidence agrees within the configured acceptance spread."
                if summary["high_precision_gate_pass"]
                else "Independent evidence conflicts; do not claim a high-precision terminal SoC or force one channel as exact truth."
            ),
            "required_follow_up": [
                "rested multi-SoC and multi-temperature current-pulse DCIR test",
                "calibrated pack current integration with an independent energy meter",
                "rested terminal OCV measurement after the final drive",
            ],
        }
    )

    if args.output:
        output = resolve(package_dir, args.output)
    else:
        layout = resolve_identification_output_layout(package_dir, profile)
        output = Path(layout["run_root"]) / "terminal_soc_consistency.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False, allow_unicode=True)
    print(output)


if __name__ == "__main__":
    main()
