#!/usr/bin/env python3
"""Run a deterministic, non-operational tutorial from bundled synthetic data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from release_placeholder import run_placeholder


for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parents[1]
ASSET_PROJECT = ROOT / "tutorial" / "assets" / "tutorial_project"
WORK_PROJECT = ROOT / "project_packages" / "tutorial_work"
OUTPUT_ROOT = ROOT / "outputs" / "tutorial"
CLEANUP_ROOT = ROOT
STAGES = ("inventory", "identify", "weather", "plan", "simulate", "preflight", "live-dry-run")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def ensure_initialized() -> None:
    if not (WORK_PROJECT / "profile.yaml").is_file():
        raise RuntimeError("先に tutorial init を実行してください。")


def initialize() -> dict:
    if not ASSET_PROJECT.is_dir():
        raise FileNotFoundError(f"tutorial assets not found: {ASSET_PROJECT}")
    if WORK_PROJECT.exists():
        raise FileExistsError(
            "tutorial_work は既に存在します。続行するか tutorial reset 後に再実行してください。"
        )
    WORK_PROJECT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ASSET_PROJECT, WORK_PROJECT)
    write_json(
        OUTPUT_ROOT / "00_init" / "tutorial_initialized.json",
        {
            "tutorial": True,
            "operational": False,
            "source": ASSET_PROJECT.relative_to(ROOT).as_posix(),
            "work_project": display_path(WORK_PROJECT),
        },
    )
    return {"initialized": True, "work_project": str(WORK_PROJECT)}


def stage_inventory() -> dict:
    ensure_initialized()
    required = [
        "profile.yaml",
        "data/identification/raw/drive_timeseries.csv",
        "data/identification/raw/battery_pulse.csv",
        "data/identification/raw/battery_rest.csv",
        "data/identification/raw/panel_sweep.csv",
        "data/route/route_profile.csv",
        "data/route/route_waypoints.csv",
        "data/route/speed_profile.csv",
        "data/weather/forecast_10min.csv",
        "data/race/drive_schedule.yaml",
        "data/race/control_stops.yaml",
        "maps/drive_eff_map.csv",
        "maps/regen_eff_map.csv",
        "maps/rint_map.csv",
        "maps/ocv_soc_curve.csv",
        "maps/panel_eff_map.csv",
        "maps/mppt_eff_map.csv",
    ]
    missing = [item for item in required if not (WORK_PROJECT / item).is_file()]
    files = []
    for path in sorted(p for p in WORK_PROJECT.rglob("*") if p.is_file()):
        files.append(
            {
                "path": path.relative_to(WORK_PROJECT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {
        "tutorial": True,
        "operational": False,
        "required_count": len(required),
        "missing": missing,
        "pass": not missing,
        "files": files,
    }
    write_json(OUTPUT_ROOT / "01_inventory" / "input_inventory.json", payload)
    if missing:
        raise RuntimeError(f"tutorial inputs missing: {missing}")
    return payload


def stage_identify() -> dict:
    ensure_initialized()
    rows = read_csv(WORK_PROJECT / "data" / "identification" / "raw" / "drive_timeseries.csv")
    aux = [float(row["aux_power_w"]) for row in rows]
    observed_pack = [
        float(row["battery_voltage_v"]) * float(row["battery_current_a"]) for row in rows
    ]
    solar = [float(row["solar_power_w"]) for row in rows]
    net_vehicle = [pack + pv for pack, pv in zip(observed_pack, solar)]
    mean_aux = sum(aux) / max(len(aux), 1)
    rmse = math.sqrt(
        sum((value - mean_aux) ** 2 for value in aux) / max(len(aux), 1)
    )
    payload = {
        "tutorial": True,
        "operational": False,
        "adoption_allowed": False,
        "method": "synthetic_tutorial_estimator",
        "samples": len(rows),
        "estimated_aux_power_w": mean_aux,
        "aux_rmse_w": rmse,
        "mean_vehicle_input_power_w": sum(net_vehicle) / max(len(net_vehicle), 1),
        "message_ja": "合成ログによる操作練習結果であり、実車MLEではありません。",
    }
    out_dir = OUTPUT_ROOT / "02_identification"
    write_json(out_dir / "tutorial_fit_summary.json", payload)
    (out_dir / "tutorial_fitted_model.yaml").write_text(
        yaml.safe_dump(
            {
                "tutorial": True,
                "operational": False,
                "model": {"P_aux": round(mean_aux, 6)},
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return payload


def stage_weather() -> dict:
    ensure_initialized()
    rows = read_csv(WORK_PROJECT / "data" / "weather" / "forecast_10min.csv")
    times = [datetime.fromisoformat(row["time"].replace("Z", "+00:00")) for row in rows]
    ghi = [float(row["GHI"]) for row in rows]
    payload = {
        "tutorial": True,
        "operational": False,
        "rows": len(rows),
        "start_utc": min(times).astimezone(timezone.utc).isoformat(),
        "end_utc": max(times).astimezone(timezone.utc).isoformat(),
        "maximum_ghi_wm2": max(ghi),
        "coverage_pass": len(rows) >= 7 and times == sorted(times),
    }
    write_json(OUTPUT_ROOT / "03_weather" / "weather_gate.json", payload)
    if not payload["coverage_pass"]:
        raise RuntimeError("tutorial weather coverage failed")
    return payload


def stage_plan() -> dict:
    ensure_initialized()
    out_dir = OUTPUT_ROOT / "04_plan"
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = out_dir / "gpu_policy_search_contract.json"
    rc = run_placeholder(
        "gpu_policy_search",
        ["--tutorial", "--output", str(contract)],
    )
    if rc != 0:
        raise RuntimeError("tutorial placeholder failed")
    policy = [
        (0.0, 34.0),
        (1.0, 38.0),
        (2.0, 36.0),
        (3.0, 40.0),
        (4.0, 0.0),
    ]
    with (out_dir / "tutorial_speed_policy.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["s_km", "v_kmh", "source"])
        for distance, speed in policy:
            writer.writerow([distance, speed, "tutorial_placeholder"])
    payload = {
        "tutorial": True,
        "operational": False,
        "adoption_allowed": False,
        "policy_points": len(policy),
        "message_ja": "GPU CEMの入出力契約だけを再現したダミー速度列です。",
    }
    write_json(out_dir / "plan_summary.json", payload)
    return payload


def stage_simulate() -> dict:
    ensure_initialized()
    policy_rows = read_csv(OUTPUT_ROOT / "04_plan" / "tutorial_speed_policy.csv")
    weather = read_csv(WORK_PROJECT / "data" / "weather" / "forecast_10min.csv")
    with (WORK_PROJECT / "profile.yaml").open("r", encoding="utf-8") as stream:
        profile = yaml.safe_load(stream)
    model = profile["model"]
    battery_wh = float(model["E_nom_Wh"]) * float(profile["simulation"]["soc0"])
    capacity_wh = float(model["E_nom_Wh"])
    mass = float(model["m"])
    crr = float(model["Crr"])
    cda = float(model["CdA"])
    aux = float(model["P_aux"])
    area = float(model["pv_area"])
    eta = float(model["pv_eta_ref"])
    start = datetime.fromisoformat(profile["simulation"]["start_utc"].replace("Z", "+00:00"))
    elapsed_h = 0.0
    trace = []
    for index, row in enumerate(policy_rows[:-1]):
        s0 = float(row["s_km"])
        s1 = float(policy_rows[index + 1]["s_km"])
        speed = max(float(row["v_kmh"]), 1.0)
        dt_h = (s1 - s0) / speed
        v_ms = speed / 3.6
        road_w = (mass * 9.80665 * crr + 0.5 * 1.2 * cda * v_ms * v_ms) * v_ms
        env = weather[min(index, len(weather) - 1)]
        pv_w = float(env["GHI"]) * area * eta
        pack_w = road_w + aux - pv_w
        battery_wh -= pack_w * dt_h
        elapsed_h += dt_h
        trace.append(
            {
                "time_utc": (start + timedelta(hours=elapsed_h)).isoformat(),
                "s_km": s1,
                "v_kmh": speed,
                "P_road_w": road_w,
                "P_pv_w": pv_w,
                "P_pack_w": pack_w,
                "soc": battery_wh / capacity_wh,
            }
        )
    out_dir = OUTPUT_ROOT / "05_simulation"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "tutorial_simulation_trace.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    payload = {
        "tutorial": True,
        "operational": False,
        "simulator": "tutorial_energy_replay",
        "finish_reached": bool(trace and trace[-1]["s_km"] >= 4.0),
        "final_soc": trace[-1]["soc"],
        "elapsed_hours": elapsed_h,
        "adoption_gate_pass": False,
        "message_ja": "操作練習用簡易replayであり、厳密MPCフルシミュレーションではありません。",
    }
    write_json(out_dir / "latest_simulation_run.json", payload)
    return payload


def stage_preflight() -> dict:
    required = [
        OUTPUT_ROOT / "01_inventory" / "input_inventory.json",
        OUTPUT_ROOT / "02_identification" / "tutorial_fit_summary.json",
        OUTPUT_ROOT / "03_weather" / "weather_gate.json",
        OUTPUT_ROOT / "04_plan" / "tutorial_speed_policy.csv",
        OUTPUT_ROOT / "05_simulation" / "latest_simulation_run.json",
    ]
    missing = [path.relative_to(ROOT).as_posix() for path in required if not path.is_file()]
    payload = {
        "tutorial": True,
        "tutorial_pass": not missing,
        "operational": False,
        "operational_adoption_pass": False,
        "missing": missing,
        "message_ja": "チュートリアル完了は本番昇格を意味しません。",
    }
    write_json(OUTPUT_ROOT / "06_preflight" / "tutorial_preflight.json", payload)
    if missing:
        raise RuntimeError(f"tutorial stages missing: {missing}")
    return payload


def stage_live_dry_run() -> dict:
    ensure_initialized()
    now = datetime.now(timezone.utc).isoformat()
    packets = [
        {
            "type": "vehicle_state",
            "timestamp_utc": now,
            "speed_kmh": 35.0,
            "soc": 0.88,
            "batt_temp_c": 29.0,
            "batt_voltage_v": 96.0,
            "batt_current_a": 5.0,
            "solar_power_w": 520.0,
        },
        {
            "type": "chase_state",
            "timestamp_utc": now,
            "lat": -12.46,
            "lon": 130.84,
            "speed_kmh": 34.8,
            "wind_speed_ms": 3.0,
            "wind_dir_deg": 90.0,
            "course_deg": 180.0,
        },
    ]
    out_dir = OUTPUT_ROOT / "07_live_dry_run"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "sample_packets.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for packet in packets:
            stream.write(json.dumps(packet, ensure_ascii=False) + "\n")
    payload = {
        "tutorial": True,
        "operational": False,
        "network_transmission_performed": False,
        "ros_launch_performed": False,
        "packet_examples": len(packets),
        "next_real_steps": [
            "実機LANのloopback試験",
            "非常停止とtimeout試験",
            "shadow road test",
            "二者による本番release gate確認",
        ],
    }
    write_json(out_dir / "live_dry_run.json", payload)
    return payload


STAGE_FUNCTIONS = {
    "inventory": stage_inventory,
    "identify": stage_identify,
    "weather": stage_weather,
    "plan": stage_plan,
    "simulate": stage_simulate,
    "preflight": stage_preflight,
    "live-dry-run": stage_live_dry_run,
}


def status() -> dict:
    stage_paths = {
        "init": OUTPUT_ROOT / "00_init" / "tutorial_initialized.json",
        "inventory": OUTPUT_ROOT / "01_inventory" / "input_inventory.json",
        "identify": OUTPUT_ROOT / "02_identification" / "tutorial_fit_summary.json",
        "weather": OUTPUT_ROOT / "03_weather" / "weather_gate.json",
        "plan": OUTPUT_ROOT / "04_plan" / "plan_summary.json",
        "simulate": OUTPUT_ROOT / "05_simulation" / "latest_simulation_run.json",
        "preflight": OUTPUT_ROOT / "06_preflight" / "tutorial_preflight.json",
        "live-dry-run": OUTPUT_ROOT / "07_live_dry_run" / "live_dry_run.json",
    }
    return {
        "tutorial": True,
        "work_project_exists": WORK_PROJECT.is_dir(),
        "stages": {name: path.is_file() for name, path in stage_paths.items()},
    }


def reset() -> dict:
    removed = []
    for target in (WORK_PROJECT, OUTPUT_ROOT):
        resolved = target.resolve()
        root = CLEANUP_ROOT.resolve()
        if root not in resolved.parents:
            raise RuntimeError(f"refusing to remove path outside repository: {resolved}")
        if resolved.exists():
            shutil.rmtree(resolved)
            removed.append(resolved.relative_to(root).as_posix())
    return {
        "tutorial": True,
        "reset": True,
        "removed": removed,
        "blank_templates_preserved": True,
        "tutorial_assets_preserved": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="日本語Solar EMSチュートリアル実行器")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    step = sub.add_parser("step")
    step.add_argument("name", choices=STAGES)
    sub.add_parser("run-all")
    sub.add_parser("status")
    sub.add_parser("reset")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "init":
        result = initialize()
    elif args.command == "step":
        result = STAGE_FUNCTIONS[args.name]()
    elif args.command == "run-all":
        if not WORK_PROJECT.exists():
            initialize()
        result = {name: STAGE_FUNCTIONS[name]() for name in STAGES}
    elif args.command == "status":
        result = status()
    elif args.command == "reset":
        result = reset()
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
