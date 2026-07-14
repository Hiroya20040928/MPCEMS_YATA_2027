"""Re-evaluate high-order Fourier GPU candidates with cylindrical magnets."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

for thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_variable] = "1"

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mpc_solarcar import magnetic_coupler_freearray_fixedheight as freearray


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-candidates", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--max-candidates", type=int, default=16)
    parser.add_argument("--per-config", type=int, default=1)
    parser.add_argument("--linear-top-k", type=int, default=4)
    parser.add_argument("--dynamic-top-k", type=int, default=2)
    parser.add_argument("--cart-mass-kg", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def select_diversified(rows, per_config, maximum):
    ranked = sorted(
        rows,
        key=lambda row: (
            int(row.get("finite_feasible", row.get("surrogate_feasible", 0))),
            float(row.get("finite_gate_count", 0.0)),
            float(row.get("finite_search_utility", -math.inf)),
            float(row.get("finite_score", row.get("score", -math.inf))),
        ),
        reverse=True,
    )
    selected = []
    used = {}
    layer_used = set()
    for pass_index in range(2):
        for row in ranked:
            label = row["config"]
            if used.get(label, 0) >= per_config:
                continue
            if pass_index == 0 and row["layers"] in layer_used:
                continue
            selected.append(row)
            used[label] = used.get(label, 0) + 1
            layer_used.add(row["layers"])
            if len(selected) >= maximum:
                return selected
    return selected


def design_from_candidate(candidate, cart_mass_kg):
    decoded = candidate["decoded_design"]
    sku = freearray.base.MAGNET_CATALOG_BY_ID[freearray.FIXED_SKU_ID]
    return freearray.FreeArrayDesign(
        magnet_sku_id=freearray.FIXED_SKU_ID,
        cart_mass_kg=float(cart_mass_kg),
        magnet_layers=int(candidate["layers"]),
        inner_angles_rad=np.asarray(decoded["inner_angles_rad"], dtype=float),
        inner_radii_m=np.asarray(decoded["inner_radii_m"], dtype=float),
        inner_tilt_rad=np.asarray(decoded["inner_tilt_rad"], dtype=float),
        outer_angles_rad=np.asarray(decoded["outer_angles_rad"], dtype=float),
        outer_radii_m=np.asarray(decoded["outer_radii_m"], dtype=float),
        outer_tilt_rad=np.asarray(decoded["outer_tilt_rad"], dtype=float),
        effective_flux_t=float(freearray.hifi.effective_flux_density_t(sku)),
        inner_support_points_xy=np.asarray(decoded["inner_support_points_xy_m"], dtype=float),
        outer_support_points_xy=np.asarray(decoded["outer_support_points_xy_m"], dtype=float),
    )


def evaluate_static_task(task):
    index, candidate, cart_mass_kg = task
    started = time.time()
    design = design_from_candidate(candidate, cart_mass_kg)
    assembly = freearray.build_assembly(design)
    assessment = freearray.assess_static_design(
        assembly,
        directions_rad=np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False),
        displacements_m=np.array([0.002, 0.004, 0.006], dtype=float),
        yaw_samples_rad=np.radians(
            np.array([-18.0, -12.0, -8.0, -4.0, -2.0, 2.0, 4.0, 8.0, 12.0, 18.0], dtype=float)
        ),
    )
    return {
        "candidate_index": index,
        "config": candidate["config"],
        "gpu_surrogate": {
            key: value for key, value in candidate.items() if key not in ("latent_vector", "decoded_design")
        },
        "design": freearray.design_to_dict(design),
        "static": json_ready(asdict(assessment)),
        "assembly": {"nominal_gap_m": assembly.nominal_gap_m, "pitch_descriptor": assembly.pitch_descriptor},
        "elapsed_s": time.time() - started,
    }


def static_assessment_from_record(record):
    return freearray.StaticAssessment(
        **{
            key: np.asarray(value, dtype=float)
            if key in {"stiffness_matrix_raw", "stiffness_matrix_scaled", "scaled_eigenvalues"}
            else value
            for key, value in record["static"].items()
        }
    )


def static_rank(record):
    static = record["static"]
    return (
        int(static["package_violation_m"] > 0.0),
        int(static["contact_count"] > 0),
        int(static["bad_attraction_count"] > 0),
        int(static["negative_restore_count"] > 0),
        int(static["negative_yaw_restore_count"] > 0),
        max(0.0, -min(static["scaled_eigenvalues"])),
        max(0.0, 0.003 - static.get("minimum_evaluated_clearance_m", static["aligned_clearance_m"])),
        -static["score"],
    )


def dynamic_summary(outcomes):
    return {
        "outcomes": [json_ready(asdict(outcome)) for outcome in outcomes],
        "contact_total": int(sum(outcome.contact_events for outcome in outcomes)),
        "penetration_max_mm": float(max(outcome.max_penetration_mm for outcome in outcomes)),
        "corridor_breach_total": int(sum(outcome.corridor_breach_count for outcome in outcomes)),
        "corridor_breach_max_mm": float(max(outcome.max_corridor_breach_mm for outcome in outcomes)),
        "dynamic_clip_total": int(sum(outcome.dynamic_clip_count for outcome in outcomes)),
        "worst_clearance_mm": float(min(outcome.min_clearance_mm for outcome in outcomes)),
        "hold_force_total": int(sum(outcome.robot_hold_force_exceeded_count for outcome in outcomes)),
        "hold_torque_total": int(sum(outcome.robot_hold_torque_exceeded_count for outcome in outcomes)),
    }


def flatten(records):
    rows = []
    for record in records:
        static = record["static"]
        linear = record.get("linear") or {}
        dynamic = record.get("dynamic") or {}
        source_score = record["gpu_surrogate"].get(
            "finite_score", record["gpu_surrogate"].get("score", math.nan)
        )
        source_feasible = record["gpu_surrogate"].get(
            "finite_feasible", record["gpu_surrogate"].get("surrogate_feasible", 0)
        )
        rows.append({
            "candidate_index": record["candidate_index"],
            "config": record["config"],
            "dimension": record["gpu_surrogate"]["dimension"],
            "gpu_score": source_score,
            "gpu_feasible": int(source_feasible),
            "exact_score": static["score"],
            "exact_min_scaled_eig": min(static["scaled_eigenvalues"]),
            "exact_linearity_r2": static["mean_linearity_r2"],
            "exact_orthogonal_ratio": static["mean_orthogonal_ratio"],
            "exact_negative_restore": static["negative_restore_count"],
            "exact_negative_yaw_restore": static["negative_yaw_restore_count"],
            "exact_bad_attraction": static["bad_attraction_count"],
            "exact_contact": static["contact_count"],
            "exact_clearance_mm": 1000.0
            * static.get("minimum_evaluated_clearance_m", static["aligned_clearance_m"]),
            "exact_package_violation_mm": 1000.0 * static["package_violation_m"],
            "linear_min_eig": min(linear["scaled_symmetric_eigenvalues"]) if linear else math.nan,
            "dynamic_feasible": record.get("dynamic_feasible", math.nan),
            "dynamic_contact_total": dynamic.get("contact_total", math.nan),
            "dynamic_corridor_breach_total": dynamic.get("corridor_breach_total", math.nan),
            "dynamic_clip_total": dynamic.get("dynamic_clip_total", math.nan),
            "dynamic_worst_clearance_mm": dynamic.get("worst_clearance_mm", math.nan),
            "elapsed_s": record["elapsed_s"],
        })
    return pd.DataFrame(rows)


def plot_results(records, frame, outdir):
    count = min(12, len(records))
    figure, axes = plt.subplots(3, 4, figsize=(14, 10))
    for axis, record in zip(axes.ravel(), sorted(records, key=static_rank)[:count]):
        design = record["design"]
        inner = 0.001 * np.asarray(design["inner_support_points_mm"], dtype=float)
        outer = 0.001 * np.asarray(design["outer_support_points_mm"], dtype=float)
        axis.plot(np.r_[inner[:, 0], inner[0, 0]], np.r_[inner[:, 1], inner[0, 1]], color="#1565c0", lw=1.4)
        axis.plot(np.r_[outer[:, 0], outer[0, 0]], np.r_[outer[:, 1], outer[0, 1]], color="#ef6c00", lw=1.4)
        axis.set_aspect("equal")
        axis.grid(True, alpha=0.15)
        axis.set_title(f"{record['config']}\nexact eig={min(record['static']['scaled_eigenvalues']):.3g}", fontsize=8)
    for axis in axes.ravel()[count:]:
        axis.axis("off")
    figure.suptitle("Cylindrical-magnet exact re-evaluation")
    figure.tight_layout()
    figure.savefig(outdir / "fourier_exact_candidates.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.5, 5.0))
    axis.scatter(frame["gpu_score"], frame["exact_min_scaled_eig"], c=np.where(frame["exact_min_scaled_eig"] > 0, "#0f766e", "#dc2626"))
    axis.axhline(0.0, color="#111827", linestyle="--")
    axis.set_xlabel("GPU surrogate score")
    axis.set_ylabel("Exact minimum scaled eigenvalue")
    axis.grid(True, alpha=0.2)
    figure.tight_layout()
    figure.savefig(outdir / "fourier_surrogate_transfer.png", dpi=180)
    plt.close(figure)


def write_report(frame, args):
    static_pass = (
        (frame["exact_min_scaled_eig"] > 0.0)
        & (frame["exact_negative_restore"] == 0)
        & (frame["exact_negative_yaw_restore"] == 0)
        & (frame["exact_contact"] == 0)
        & (frame["exact_package_violation_mm"] <= 0.0)
    )
    dynamic = frame[frame["dynamic_feasible"].notna()]
    lines = [
        "# 高次Fourier・自由磁石配列の厳密再評価",
        "",
        "## 結論",
        "",
        f"- GPU候補の円柱磁石Magpylib再評価: {len(frame)}件",
        f"- 最小剛性固有値が正: {int((frame['exact_min_scaled_eig'] > 0).sum())}件",
        f"- 静的安全条件を同時充足: {int(static_pass.sum())}件",
        f"- 動的hard gate: {len(dynamic)}件中 {int(dynamic['dynamic_feasible'].fillna(0).sum())}件合格",
        "",
        "この計算は候補生成と数値反証の段階であり、FEM・実測前に実機性能を保証しない。",
        "購入数は無制限としたが、搭載数は13 mm磁石の非重複、100 mm半径の取付領域、78 mm相当の積層高さで有限となる。",
        "64次Fourier級数は角を近似できるが、有限次数で数学的な完全直角や全連続形状を網羅するものではない。",
        "",
        "## 数値結果",
        "",
        "| config | dim | GPU score | exact min eig | R2 | leakage | clearance mm | failures | dynamic |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in frame.sort_values("exact_min_scaled_eig", ascending=False).iterrows():
        failures = int(row["exact_negative_restore"] + row["exact_negative_yaw_restore"] + row["exact_contact"])
        dynamic_value = "-" if pd.isna(row["dynamic_feasible"]) else str(int(row["dynamic_feasible"]))
        lines.append(
            f"| {row['config']} | {int(row['dimension'])} | {row['gpu_score']:.3g} | {row['exact_min_scaled_eig']:.6g} | "
            f"{row['exact_linearity_r2']:.3f} | {row['exact_orthogonal_ratio']:.3f} | {row['exact_clearance_mm']:.2f} | {failures} | {dynamic_value} |"
        )
    lines.extend(["", "## 再現条件", "", f"- 台車質量: {args.cart_mass_kg:g} kg", f"- GPU候補: `{args.gpu_candidates}`"])
    (args.outdir / "fourier_exact_report_ja.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    candidates = json.loads(args.gpu_candidates.read_text(encoding="utf-8"))
    if args.max_layers is not None:
        candidates = [candidate for candidate in candidates if int(candidate["layers"]) <= args.max_layers]
    selected = select_diversified(candidates, args.per_config, args.max_candidates)
    records_path = args.outdir / "fourier_exact_records.json"
    records = []
    if args.resume and records_path.exists():
        records = json.loads(records_path.read_text(encoding="utf-8"))
    completed_indices = {int(record["candidate_index"]) for record in records}
    tasks = [
        (index, candidate, args.cart_mass_kg)
        for index, candidate in enumerate(selected)
        if index not in completed_indices
    ]
    if args.workers <= 1:
        records.extend(evaluate_static_task(task) for task in tasks)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(evaluate_static_task, task) for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                records.append(future.result())
                records.sort(key=lambda item: item["candidate_index"])
                records_path.write_text(
                    json.dumps(records, indent=2), encoding="utf-8"
                )
                (args.outdir / "fourier_exact_status.json").write_text(
                    json.dumps(
                        {"phase": "static", "completed": len(records), "total": len(selected)}, indent=2
                    ),
                    encoding="utf-8",
                )

    records_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    ranked = sorted(records, key=static_rank)
    assemblies = {}
    assessments = {}
    for record in ranked[: max(args.linear_top_k, args.dynamic_top_k)]:
        design = freearray.design_from_dict(record["design"])
        assemblies[record["candidate_index"]] = freearray.build_assembly(design)
        assessments[record["candidate_index"]] = static_assessment_from_record(record)
    for record in ranked[: args.linear_top_k]:
        linear = freearray.assess_linear_restore_objective(assemblies[record["candidate_index"]])
        record["linear"] = json_ready(asdict(linear))
    for record in ranked[: args.dynamic_top_k]:
        index = record["candidate_index"]
        outcomes = freearray.evaluate_dynamic_suite(
            assemblies[index],
            scenarios=[freearray.build_avoid_return_scenario(), freearray.build_straight_lateral_pulse_scenario()],
            record_best_history=False,
            seed=args.seed + index,
            replica_count=1,
        )
        feasible, priority = freearray.candidate_priority(assessments[index], outcomes)
        record["dynamic"] = dynamic_summary(outcomes)
        record["dynamic_feasible"] = int(feasible)
        record["dynamic_priority"] = float(priority)

    (args.outdir / "fourier_exact_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    frame = flatten(records)
    frame.to_csv(args.outdir / "fourier_exact_summary.csv", index=False)
    plot_results(records, frame, args.outdir)
    write_report(frame, args)
    result = {
        "candidate_count": len(frame),
        "exact_positive_spd_count": int((frame["exact_min_scaled_eig"] > 0).sum()),
        "dynamic_evaluated_count": int(frame["dynamic_feasible"].notna().sum()),
        "dynamic_feasible_count": int(frame["dynamic_feasible"].fillna(0).sum()),
        "best_exact_min_scaled_eig": float(frame["exact_min_scaled_eig"].max()),
    }
    (args.outdir / "fourier_exact_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
