#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import multiprocessing as mp
import os
import shutil
import stat
import subprocess
import sys
import textwrap
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.optimize import minimize, minimize_scalar
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mpc_solarcar.model import Params, SolarCarModel
from mpc_solarcar.route_utils import interpolate_profile, interpolate_route, interpolate_route_heading
from mpc_solarcar.utils_maps import bilinear_interp


_FORK_JOINT_OBJECTIVE = None


def _fork_joint_minimize(payload: tuple[int, int, np.ndarray, list[tuple[float, float]], int]) -> dict:
    """Optimize one joint-fit start in a forked Slurm worker.

    The objective closes over large replay arrays and cannot be pickled. Linux
    fork inherits it copy-on-write; Windows keeps the deterministic serial path.
    """
    start_index, start_count, start, bounds, maxiter = payload
    if _FORK_JOINT_OBJECTIVE is None:
        raise RuntimeError("forked joint objective is not initialized")
    nfev = 0
    best = float("inf")
    started = time.monotonic()

    def tracked_objective(x: np.ndarray) -> float:
        nonlocal nfev, best
        score = float(_FORK_JOINT_OBJECTIVE(x))
        nfev += 1
        best = min(best, score)
        if nfev == 1 or nfev % 100 == 0:
            print(
                "[joint-fit] local optimization "
                f"{start_index}/{start_count} heartbeat "
                f"(nfev={nfev}, best={best:.6g}, "
                f"elapsed_s={time.monotonic() - started:.1f}, pid={os.getpid()})",
                flush=True,
            )
        return score

    start_score = tracked_objective(start)
    print(
        "[joint-fit] local optimization "
        f"{start_index}/{start_count} started "
        f"(objective={start_score:.6g}, maxiter={int(maxiter)}, pid={os.getpid()})",
        flush=True,
    )
    result = None
    error = ""
    try:
        result = minimize(
            tracked_objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": int(maxiter)},
        )
    except Exception as exc:  # pragma: no cover - compute-node diagnostic path
        error = f"{type(exc).__name__}: {exc}"
    candidate, used_optimizer_iterate = finite_optimizer_candidate(result, start)
    score = float(_FORK_JOINT_OBJECTIVE(candidate))
    return {
        "index": int(start_index),
        "x": np.asarray(candidate, dtype=float),
        "score": score,
        "nit": int(getattr(result, "nit", 0) or 0),
        "nfev": int(getattr(result, "nfev", nfev) or nfev),
        "success": bool(result is not None and result.success),
        "candidate_used": bool(used_optimizer_iterate),
        "error": error,
    }

DEFAULT_SRC_PACKAGE_NAME = "bwsc2025_public"
DEFAULT_PACKAGE_NAME = "bwsc2025_fitted_mle4"
DEFAULT_FIXED_MASS_KG = 235.0
DEFAULT_PROFILE_UPPER_MAX_ITER = 24
SRC_PACKAGE_NAME = DEFAULT_SRC_PACKAGE_NAME
PACKAGE_NAME = DEFAULT_PACKAGE_NAME
SRC_PACKAGE = ROOT / "project_packages" / SRC_PACKAGE_NAME
OUT_PACKAGE = ROOT / "project_packages" / PACKAGE_NAME
DATA_ARCHIVE_ROOT = ROOT / "docs" / "データ整理、分析-20260624T133933Z-3-001" / "データ整理、分析"
SCRUTINEERING_ROOT = ROOT / "docs" / "車検資料-20260624T134045Z-3-001" / "車検資料"
REFERENCE_DOC_ROOT = ROOT / "docs" / "資料-20260624T134114Z-3-001" / "資料"
TIMEZONE_LOCAL = ZoneInfo("Australia/Darwin")
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_CACHE_SCHEMA_VERSION = 3
ACTUAL_RACE_END_KM = 2831.0
OFFICIAL_CLASSIFIED_DISTANCE_KM = 2720.0
RACE_START_LOCAL = datetime(2025, 8, 24, 8, 21, 0, tzinfo=TIMEZONE_LOCAL)
NOMINAL_WEATHER_FETCH_START_DATE = "2025-08-23"
NOMINAL_WEATHER_FETCH_END_DATE = "2025-08-31"
FIT_RESAMPLE_SEC = 120
REPORT_DATE = "2026-07-07"
WEATHER_SAMPLE_STEP_KM = 25.0
WEATHER_BATCH_SIZE = 12
PV_FIT_RESAMPLE_SEC = 60
BWSC_RULES_URL = "https://assets.worldsolarchallenge.org/app/uploads/2024/10/04152314/3290_2025_bwsc_regulations_release_v10_published_05062024.pdf"
BWSC_ROUTE_NOTES_URL = "https://assets.worldsolarchallenge.org/app/uploads/2025/07/13131527/2025-BWSC-Route-Notes-V1-FINAL-PRINT-Published-13072025.pdf"
PV_EFFECTIVE_RATIO_WINDOW = 121
PV_TCELL_SEED_GAIN = 0.03
PV_FIT_MAXITER = 200
BATTERY_FIT_MAXITER = 260
MOTION_FIT_MAXITER = 320
JOINT_FIT_MAXITER = 180
BATTERY_RESTART_COUNT = 6
MOTION_RESTART_COUNT = 8
JOINT_RESTART_COUNT = 8
JOINT_RANDOM_START_COUNT = 28
JOINT_LOCAL_TOPK = 10
JOINT_OBJECTIVE_POWER_WEIGHT = 14.0
JOINT_OBJECTIVE_VOLTAGE_WEIGHT = 9.0
JOINT_OBJECTIVE_POWER_BIAS_WEIGHT = 3.0
JOINT_OBJECTIVE_DISTANCE_ENERGY_WEIGHT = 12.0
JOINT_OBJECTIVE_DISTANCE_ENERGY_SCALE_WH = 35.0
JOINT_OBJECTIVE_DISTANCE_ENERGY_WINDOW_KM = 25.0
JOINT_OBJECTIVE_STAGE_ANCHOR_WEIGHT = 2.0
JOINT_ACCEPT_POWER_RMSE_MARGIN_W = 8.0
JOINT_ACCEPT_VOLTAGE_RMSE_MARGIN_V = 0.75
INVALID_PACK_VOLTAGE_MIN_V = 70.0
REST_SOC_VOLTAGE_MIN_V = 60.0
REST_SOC_CURRENT_MAX_A = 2.5
REST_SOC_SPEED_MAX_KMH = 1.0
REST_SOC_SIGMA = 0.05
STAGE_ANCHOR_SOC_SIGMA = 0.030
STAGE_ANCHOR_VOLTAGE_SIGMA_V = 1.00
STAGE_ANCHOR_MIN_DWELL_SEC = 900.0
STAGE_ANCHOR_WINDOW_SEC = 900.0
TERMINAL_SOC_SIGMA = 0.020
TERMINAL_VOLTAGE_SIGMA_V = 0.75
POST_REFINE_MAXITER = 70
POST_REFINE_RANDOM_START_COUNT = 12
POST_REFINE_LOCAL_TOPK = 5
POST_REFINE_SEED = 20260710

BATTERY_PRIOR_E_NOM_WH = 3011.0
BATTERY_PRIOR_E_NOM_SIGMA_WH = 180.0
BATTERY_E_NOM_MIN_WH = 2400.0
BATTERY_E_NOM_MAX_WH = BATTERY_PRIOR_E_NOM_WH
BATTERY_PRIOR_SOC0_SIGMA = 0.04
BATTERY_PRIOR_RINT_SCALE = 0.93
BATTERY_PRIOR_RINT_SIGMA = 0.03
BATTERY_RINT_SCALE_MIN = 0.90
BATTERY_RINT_SCALE_MAX = 0.96
BATTERY_DCIR_LOG_SIGMA = 0.12
BATTERY_DCIR_OBJECTIVE_WEIGHT = 300.0
BATTERY_DCIR_DELTA_I_MIN_A = 1.0
BATTERY_DCIR_DELTA_I_MAX_A = 15.0
BATTERY_DCIR_MIN_OHM = 0.05
BATTERY_DCIR_MAX_OHM = 0.50
BATTERY_PRIOR_RLINE_OHM = 0.010
BATTERY_PRIOR_RLINE_SIGMA_OHM = 0.003
BATTERY_RLINE_MIN_OHM = 0.005
BATTERY_RLINE_MAX_OHM = 0.012
BATTERY_PRIOR_ETA_CHARGE = 0.990
BATTERY_PRIOR_ETA_SIGMA = 0.01
BATTERY_ETA_CHARGE_MIN = 0.97
BATTERY_ETA_CHARGE_MAX = 0.999
BATTERY_CELL_NOMINAL_CAPACITY_AH = 5.5
BATTERY_NOMINAL_VOLTAGE_V = BATTERY_PRIOR_E_NOM_WH / (
    BATTERY_CELL_NOMINAL_CAPACITY_AH * 6.0
)
NOMINAL_FINISH_SOC_TARGET = 0.12
CONTROL_STOP_MIN_DWELL_SEC = 1500.0

MOTION_PRIOR_CDA = 0.11
MOTION_PRIOR_CDA_SIGMA = 0.02
MOTION_PRIOR_CRR = 0.006
MOTION_PRIOR_CRR_SIGMA = 0.003
MOTION_PRIOR_P_AUX_W = 21.0
MOTION_PRIOR_P_AUX_SIGMA_W = 5.0
MOTION_PRIOR_GRADE_SCALE = 1.0
MOTION_PRIOR_GRADE_SIGMA = 0.15
MOTION_PRIOR_DRIVE_EFF_SCALE = 1.02
MOTION_PRIOR_DRIVE_EFF_SIGMA = 0.05
MOTION_PRIOR_HEADWIND_GAIN = 0.12
MOTION_PRIOR_HEADWIND_SIGMA = 0.10
MAP_SHAPE_MAXITER = 220
MAP_SHAPE_PANEL_MPPT_PANEL_SHARE = 0.85
MAP_SHAPE_PANEL_RATIO_BOUNDS = (0.70, 1.35)
MAP_SHAPE_DRIVE_RATIO_BOUNDS = (0.85, 1.15)
MAP_SHAPE_REGEN_RATIO_BOUNDS = (0.80, 1.20)
MAP_SHAPE_RINT_RATIO_BOUNDS = (0.60, 1.80)
MAP_SHAPE_LOG_BOUND = 0.35
MAP_SHAPE_MIN_SAMPLES = 16
MAP_SHAPE_HOLDOUT_RMSE_RATIO_MAX = 1.0
BATTERY_TEST_DISCHARGE_CURRENT_A = 10.0
BATTERY_TEST_PARALLEL_COUNT = 9.0
BATTERY_PACK_SERIES_COUNT = 25.0
BATTERY_PACK_PARALLEL_COUNT = 6.0
BATTERY_CELL_MAX_CHARGE_V = 4.35
BATTERY_PACK_MAX_CHARGE_V = BATTERY_CELL_MAX_CHARGE_V * BATTERY_PACK_SERIES_COUNT
BATTERY_CELL_AC_IMPEDANCE_OHM = 0.010
PANEL_BARE_EFF_REF = 0.242
PANEL_TEMP_COEFF_PER_C = -0.0032
MPPT_BASE_EFF = 0.970
MPPT_SELF_POWER_W = 2.0
REGEN_FROM_DRIVE_SCALE = 0.92


DAY_FILES = [
    (1, "2025-08-24", DATA_ARCHIVE_ROOT / "zpデータ" / "zp加工データ" / "ZP_Data0824day1.csv"),
    (2, "2025-08-25", DATA_ARCHIVE_ROOT / "zpデータ" / "zp加工データ" / "ZP_Data0825day2.csv"),
    (3, "2025-08-26", DATA_ARCHIVE_ROOT / "zpデータ" / "zp加工データ" / "ZP_Data0826day3.csv"),
    (4, "2025-08-27", DATA_ARCHIVE_ROOT / "zpデータ" / "zp加工データ" / "ZP_Data0827day4.csv"),
    (5, "2025-08-28", DATA_ARCHIVE_ROOT / "zpデータ" / "zp加工データ" / "ZP_Data0828day5.csv"),
    (6, "2025-08-29", DATA_ARCHIVE_ROOT / "zpデータ" / "zp加工データ" / "ZP_Data0829day6.csv"),
]

DEM_CSV = DATA_ARCHIVE_ROOT / "勾配情報" / "route_100m_dem.csv"
DISCHARGE_TEST_CSV = DATA_ARCHIVE_ROOT / "電圧、SoC推定グラフ" / "2024_05_26_DischargeTest.csv"
BATTERY_OCV_XLSX = DATA_ARCHIVE_ROOT / "電圧、SoC推定グラフ" / "放電実験データからのSOC_V対応表.xlsx"
TIME_MEMO_PDF = DATA_ARCHIVE_ROOT / "BWSC2025 時系列別メモ.pdf"
POINTS_PDF = DATA_ARCHIVE_ROOT / "BWSC2025各ポイント緯度経度.pdf"
BATTERY_SOC_PDF = DATA_ARCHIVE_ROOT / "BWSC2025バッテリーSoC推測.pdf"
TROUBLE_DOCX = SCRUTINEERING_ROOT / "電装" / "【電装】BWSC走行中トラブル.docx"
MOTOR_DYNO_XLSX = REFERENCE_DOC_ROOT / "モーター" / "WSC_20230915_和歌山大学様_M2096_特性データ.xlsx"
PANEL_SPEC_PDF = REFERENCE_DOC_ROOT / "パネル" / "2024-NOM-E66Me3-125X125-Sunpower-JPNOM-ST-仕様書.pdf"
PANEL_REAL_CONDITION_PDF = REFERENCE_DOC_ROOT / "パネル" / "ソーラーパネル仕様書(Sun Power).pdf"
MPPT_MANUAL_PDF = REFERENCE_DOC_ROOT / "MPPT" / "昇圧型ＭＰＰＴ　ＰＴ２０９Ｕ.PDF"


def local_dt(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=TIMEZONE_LOCAL)


EVENT_ANCHORS = [
    {"ts_local": "2025-08-24T08:21:00", "s_km": 0.0, "label": "Day1 start"},
    {"ts_local": "2025-08-24T11:27:00", "s_km": 192.0, "label": "Emerald Springs stop in"},
    {"ts_local": "2025-08-24T11:37:00", "s_km": 192.0, "label": "Emerald Springs stop out"},
    {"ts_local": "2025-08-24T12:08:00", "s_km": 222.0, "label": "Hatch repair in"},
    {"ts_local": "2025-08-24T12:12:00", "s_km": 222.0, "label": "Hatch repair out"},
    {"ts_local": "2025-08-24T13:43:35", "s_km": 322.0, "label": "CS1 in"},
    {"ts_local": "2025-08-24T14:15:00", "s_km": 322.0, "label": "CS1 out"},
    {"ts_local": "2025-08-24T17:09:00", "s_km": 535.0, "label": "Day1 end"},
    {"ts_local": "2025-08-24T18:16:00", "s_km": 535.0, "label": "Day1 charge end"},
    {"ts_local": "2025-08-25T07:06:00", "s_km": 535.0, "label": "Day2 charge start"},
    {"ts_local": "2025-08-25T08:09:00", "s_km": 535.0, "label": "Day2 start"},
    {"ts_local": "2025-08-25T09:35:59", "s_km": 631.0, "label": "CS2 in"},
    {"ts_local": "2025-08-25T10:05:59", "s_km": 631.0, "label": "CS2 out"},
    {"ts_local": "2025-08-25T15:17:25", "s_km": 988.0, "label": "CS3 in"},
    {"ts_local": "2025-08-25T15:47:25", "s_km": 988.0, "label": "CS3 out"},
    {"ts_local": "2025-08-25T17:05:00", "s_km": 1074.0, "label": "Day2 end"},
    {"ts_local": "2025-08-25T17:33:55", "s_km": 1074.0, "label": "MPPT fault fixed"},
    {"ts_local": "2025-08-25T18:16:00", "s_km": 1074.0, "label": "Day2 charge end"},
    {"ts_local": "2025-08-26T06:52:00", "s_km": 1074.0, "label": "Day3 charge start"},
    {"ts_local": "2025-08-26T08:05:00", "s_km": 1074.0, "label": "Day3 start"},
    {"ts_local": "2025-08-26T08:15:00", "s_km": 1079.0, "label": "Noise check in"},
    {"ts_local": "2025-08-26T08:20:00", "s_km": 1079.0, "label": "Noise check out"},
    {"ts_local": "2025-08-26T10:13:56", "s_km": 1212.3, "label": "CS4 in"},
    {"ts_local": "2025-08-26T10:43:56", "s_km": 1212.3, "label": "CS4 out"},
    {"ts_local": "2025-08-26T14:50:52", "s_km": 1496.0, "label": "CS5 in"},
    {"ts_local": "2025-08-26T15:20:52", "s_km": 1496.0, "label": "CS5 out"},
    {"ts_local": "2025-08-26T16:57:00", "s_km": 1605.0, "label": "Day3 end"},
    {"ts_local": "2025-08-26T17:42:00", "s_km": 1605.0, "label": "Day3 charge end"},
    {"ts_local": "2025-08-27T07:06:00", "s_km": 1605.0, "label": "Day4 charge start"},
    {"ts_local": "2025-08-27T08:00:00", "s_km": 1605.0, "label": "Day4 start"},
    {"ts_local": "2025-08-27T09:34:51", "s_km": 1694.0, "label": "CS6 in"},
    {"ts_local": "2025-08-27T10:04:51", "s_km": 1694.0, "label": "CS6 out"},
    {"ts_local": "2025-08-27T15:30:00", "s_km": 2053.0, "label": "Low SOC stop in"},
    {"ts_local": "2025-08-27T16:20:00", "s_km": 2053.0, "label": "Low SOC stop out"},
    {"ts_local": "2025-08-27T16:49:00", "s_km": 2088.0, "label": "Day4 end"},
    {"ts_local": "2025-08-27T18:18:00", "s_km": 2088.0, "label": "Day4 charge end"},
    {"ts_local": "2025-08-28T07:16:00", "s_km": 2088.0, "label": "Day5 charge start"},
    {"ts_local": "2025-08-28T08:35:00", "s_km": 2088.0, "label": "Day5 start"},
    {"ts_local": "2025-08-28T09:59:10", "s_km": 2181.0, "label": "CS7 in"},
    {"ts_local": "2025-08-28T10:29:10", "s_km": 2181.0, "label": "CS7 out"},
    {"ts_local": "2025-08-28T10:31:00", "s_km": 2181.0, "label": "Puncture in"},
    {"ts_local": "2025-08-28T10:37:00", "s_km": 2181.0, "label": "Puncture out"},
    {"ts_local": "2025-08-28T11:51:00", "s_km": 2262.0, "label": "Hatch flutter"},
    {"ts_local": "2025-08-28T12:47:00", "s_km": 2329.0, "label": "Hatch repair in"},
    {"ts_local": "2025-08-28T12:50:00", "s_km": 2329.0, "label": "Hatch repair out"},
    {"ts_local": "2025-08-28T14:19:00", "s_km": 2430.0, "label": "Road works light in"},
    {"ts_local": "2025-08-28T14:26:00", "s_km": 2430.0, "label": "Road works light out"},
    {"ts_local": "2025-08-28T14:30:21", "s_km": 2434.0, "label": "CS8 in"},
    {"ts_local": "2025-08-28T15:00:21", "s_km": 2434.0, "label": "CS8 out"},
    {"ts_local": "2025-08-28T16:59:00", "s_km": 2562.0, "label": "Day5 end"},
    {"ts_local": "2025-08-28T17:53:00", "s_km": 2562.0, "label": "Day5 charge end"},
    {"ts_local": "2025-08-29T08:45:00", "s_km": 2562.0, "label": "Day6 start"},
    {"ts_local": "2025-08-29T08:56:00", "s_km": 2574.0, "label": "Road works light in"},
    {"ts_local": "2025-08-29T08:57:30", "s_km": 2574.0, "label": "Road works light out"},
    {"ts_local": "2025-08-29T09:08:00", "s_km": 2584.0, "label": "ZP issue in"},
    {"ts_local": "2025-08-29T10:18:00", "s_km": 2584.0, "label": "ZP issue out"},
    {"ts_local": "2025-08-29T12:27:47", "s_km": 2720.0, "label": "CS9 in"},
    {"ts_local": "2025-08-29T12:57:47", "s_km": 2720.0, "label": "CS9 out"},
    {"ts_local": "2025-08-29T14:46:00", "s_km": 2831.0, "label": "Retire"},
]


EXCLUDE_INTERVALS = [
    {
        "start_local": "2025-08-25T11:23:55",
        "end_local": "2025-08-25T17:33:55",
        "reason": "mppt_crimp_fault",
        "exclude_power_fit": True,
        "exclude_voltage_fit": False,
        "exclude_weather_fit": True,
    },
    {
        "start_local": "2025-08-29T09:08:00",
        "end_local": "2025-08-29T10:18:00",
        "reason": "zp_voltage_display_fault",
        "exclude_power_fit": True,
        "exclude_voltage_fit": True,
        "exclude_weather_fit": False,
    },
    {
        "start_local": "2025-08-29T12:57:47",
        "end_local": "2025-08-29T14:46:00",
        "reason": "dust_truck_slipstream",
        "exclude_power_fit": True,
        "exclude_voltage_fit": False,
        "exclude_weather_fit": False,
    },
    {
        "start_local": "2025-08-24T12:08:00",
        "end_local": "2025-08-24T12:12:00",
        "reason": "maintenance_stop",
        "exclude_power_fit": True,
        "exclude_voltage_fit": False,
        "exclude_weather_fit": False,
    },
    {
        "start_local": "2025-08-26T08:15:00",
        "end_local": "2025-08-26T08:20:00",
        "reason": "noise_check_stop",
        "exclude_power_fit": True,
        "exclude_voltage_fit": False,
        "exclude_weather_fit": False,
    },
    {
        "start_local": "2025-08-28T10:31:00",
        "end_local": "2025-08-28T10:37:00",
        "reason": "puncture_stop",
        "exclude_power_fit": True,
        "exclude_voltage_fit": False,
        "exclude_weather_fit": False,
    },
    {
        "start_local": "2025-08-28T12:47:00",
        "end_local": "2025-08-28T12:50:00",
        "reason": "hatch_repair_stop",
        "exclude_power_fit": True,
        "exclude_voltage_fit": False,
        "exclude_weather_fit": False,
    },
]


@dataclass
class PvFitResult:
    panel_gain: float
    tcell_gain_c_per_wm2: float
    objective: float
    solar_rmse_w: float
    irradiance_source: str = "GHI_archive"
    operating_state: str = "moving"
    sample_count: int = 0
    stop_tilt_fraction: float = 0.0
    stop_solar_rmse_w: float = float("nan")
    stop_sample_count: int = 0


@dataclass
class BatteryFitResult:
    soc0: float
    e_nom_wh: float
    rint_scale: float
    r_line_ohm: float
    eta_charge: float
    objective: float
    voltage_rmse_v: float


@dataclass
class MotionFitResult:
    cda: float
    crr: float
    p_aux_w: float
    grade_scale: float
    drive_eff_scale: float
    headwind_gain: float
    objective: float
    power_rmse_w: float
    residual_sigma_w: float
    regen_utilization: float = 1.0
    regen_sample_count: int = 0
    regen_fit_rmse_w: float = float("nan")


@dataclass
class PostRefineResult:
    panel_gain_factor: float
    cda_factor: float
    crr_factor: float
    drive_eff_factor: float
    headwind_gain_factor: float
    e_nom_factor: float
    rint_factor: float
    objective: float
    accepted: bool
    power_rmse_clean_w: float
    voltage_rmse_clean_v: float
    retire_anchor_soc_error: float
    retire_anchor_voltage_error_v: float


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def append_reason(log_df: pd.DataFrame, mask: pd.Series, reason: str) -> None:
    if not mask.any():
        return
    current = log_df.loc[mask, "exclude_reason"].fillna("").astype(str)
    combined = np.where(current.str.len() > 0, current + ";" + reason, reason)
    log_df.loc[mask, "exclude_reason"] = combined


def log_stage(message: str) -> None:
    print(f"[{PACKAGE_NAME}] {message}", flush=True)
    try:
        stage_log = OUT_PACKAGE / "outputs" / "build_stage_log.txt"
        ensure_dir(stage_log.parent)
        with stage_log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"{datetime.now().isoformat()} [{PACKAGE_NAME}] {message}\n")
    except Exception:
        pass


def remove_tree_force(path: Path) -> None:
    def _onexc(func, target, excinfo):
        try:
            os.chmod(target, stat.S_IWRITE)
        except Exception:
            pass
        func(target)

    if path.exists():
        shutil.rmtree(path, onexc=_onexc)


def robust_read_csv(path: Path) -> pd.DataFrame:
    errors = []
    for enc in ("utf-8-sig", "cp932", "utf-8", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as exc:  # pragma: no cover - diagnostic path
            errors.append(f"{enc}: {exc}")
    raise RuntimeError(f"failed to read {path}: {' | '.join(errors)}")


def read_excel_any(path: Path, **kwargs) -> pd.DataFrame:
    errors = []
    for engine in (None, "openpyxl"):
        try:
            if engine is None:
                return pd.read_excel(path, **kwargs)
            return pd.read_excel(path, engine=engine, **kwargs)
        except Exception as exc:  # pragma: no cover - diagnostic path
            errors.append(f"{engine or 'default'}: {exc}")
    try:
        payload = read_bytes_with_writer_sharing(path)
    except Exception as exc:  # pragma: no cover - diagnostic path
        errors.append(f"shared-read snapshot: {exc}")
    else:
        for engine in (None, "openpyxl"):
            try:
                stream = io.BytesIO(payload)
                if engine is None:
                    return pd.read_excel(stream, **kwargs)
                return pd.read_excel(stream, engine=engine, **kwargs)
            except Exception as exc:  # pragma: no cover - diagnostic path
                errors.append(f"shared-read {engine or 'default'}: {exc}")
    raise RuntimeError(f"failed to read excel {path}: {' | '.join(errors)}")


def read_bytes_with_writer_sharing(path: Path) -> bytes:
    """Read a Windows evidence file without replacing it when Excel holds it open."""
    try:
        return Path(path).read_bytes()
    except PermissionError:
        if os.name != "nt":
            raise
    import ctypes
    import msvcrt
    from ctypes import wintypes

    create_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    handle = create_file(
        os.fspath(Path(path).resolve()),
        0x80000000,  # GENERIC_READ
        0x00000001 | 0x00000002 | 0x00000004,  # SHARE_READ | WRITE | DELETE
        None,
        3,  # OPEN_EXISTING
        0x80,  # FILE_ATTRIBUTE_NORMAL
        None,
    )
    invalid_handle = ctypes.c_void_p(-1).value
    if handle == invalid_handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(int(handle), os.O_RDONLY)
    except Exception:
        ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(handle)
        raise
    with os.fdopen(descriptor, "rb") as stream:
        return stream.read()


def find_column(columns: Iterable[object], *tokens: str) -> str:
    lowered = [str(col).strip().lower() for col in columns]
    for token in tokens:
        token_l = token.lower()
        for raw, low in zip(columns, lowered):
            if token_l in low:
                return str(raw)
    raise KeyError(f"missing expected column tokens {tokens} in {list(columns)}")


def write_map_csv(index_vals: np.ndarray, column_vals: np.ndarray, values: np.ndarray, out_csv: Path) -> Path:
    df = pd.DataFrame(np.asarray(values, dtype=float), index=np.asarray(index_vals, dtype=float), columns=np.asarray(column_vals, dtype=float))
    ensure_dir(out_csv.parent)
    df.to_csv(out_csv)
    return out_csv


def interpolate_to_reference_grid(
    samples_df: pd.DataFrame,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    *,
    x_col: str,
    y_col: str,
    value_col: str,
    lower: float,
    upper: float,
) -> np.ndarray:
    pts = samples_df[[x_col, y_col]].to_numpy(dtype=float)
    vals = samples_df[value_col].to_numpy(dtype=float)
    grid_x, grid_y = np.meshgrid(np.asarray(x_grid, dtype=float), np.asarray(y_grid, dtype=float), indexing="ij")
    z_lin = griddata(pts, vals, (grid_x, grid_y), method="linear")
    z_near = griddata(pts, vals, (grid_x, grid_y), method="nearest")
    z = np.where(np.isfinite(z_lin), z_lin, z_near)
    if not np.isfinite(z).all():
        fill = float(np.nanmedian(vals))
        z = np.where(np.isfinite(z), z, fill)
    return np.clip(z, lower, upper)


def to_utc(dt_local: datetime) -> datetime:
    return dt_local.astimezone(timezone.utc)


def timestamp_ns(value) -> int:
    return int(pd.Timestamp(value).value)


def series_timestamp_ns(values: pd.Series) -> np.ndarray:
    return np.array([timestamp_ns(value) for value in values], dtype=np.int64)


def series_timestamp_s(values: pd.Series) -> np.ndarray:
    return series_timestamp_ns(values).astype(float) / 1.0e9


def iso_z(dt_obj: datetime) -> str:
    return dt_obj.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def smooth_series(values: pd.Series, window: int, min_periods: int = 1) -> pd.Series:
    return values.rolling(window=window, center=True, min_periods=min_periods).median().bfill().ffill()


def clip_series(values: pd.Series, lo: float, hi: float) -> pd.Series:
    return values.clip(lower=lo, upper=hi)


def load_event_anchors() -> List[dict]:
    anchors = []
    for item in EVENT_ANCHORS:
        anchors.append({**item, "ts_local": local_dt(item["ts_local"])})
    return sorted(anchors, key=lambda d: d["ts_local"])


def classify_stop(label: str) -> str:
    name = str(label or "").strip().lower()
    if name.startswith("cs"):
        return "control_stop"
    if "road works light" in name or "red light" in name:
        return "traffic_stop"
    if "low soc" in name:
        return "strategy_stop"
    if any(token in name for token in ("repair", "issue", "puncture", "noise check")):
        return "trouble_stop"
    return "unscheduled_stop"


def build_stop_records() -> List[dict]:
    anchors = load_event_anchors()
    stops = []
    for a, b in zip(anchors[:-1], anchors[1:]):
        if abs(float(a["s_km"]) - float(b["s_km"])) > 1.0e-9:
            continue
        dwell_sec = float((b["ts_local"] - a["ts_local"]).total_seconds())
        if dwell_sec < 30.0:
            continue
        label = str(a["label"]).replace(" in", "")
        if "charge" in label.lower():
            continue
        if label.endswith("start") or label.endswith("end"):
            continue
        kind = classify_stop(label)
        stops.append(
            {
                "label": label,
                "kind": kind,
                "is_control_stop": kind == "control_stop",
                "s_km": float(a["s_km"]),
                "dwell_sec": dwell_sec,
                "start_local": a["ts_local"].isoformat(),
                "end_local": b["ts_local"].isoformat(),
                "start_utc": iso_z(a["ts_local"]),
                "end_utc": iso_z(b["ts_local"]),
            }
        )
    return stops


def load_processed_day_logs() -> pd.DataFrame:
    rows = []
    for day_idx, date_text, csv_path in DAY_FILES:
        df = robust_read_csv(csv_path).copy()
        expected = [
            "Solar[A]",
            "Battery[A]",
            "Main_Volt[V]",
            "Solar_Watt[W]",
            "Battery_Watt[W]",
            "Sub_Volt[V]",
            "Speed[kmh]",
            "time",
        ]
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise ValueError(f"{csv_path} missing columns: {missing}")
        base_date = datetime.fromisoformat(date_text)
        parsed_local = []
        for raw in df["time"].astype(str):
            hh, mm, ss = [int(part) for part in raw.split(":")]
            parsed_local.append(datetime(base_date.year, base_date.month, base_date.day, hh, mm, ss, tzinfo=TIMEZONE_LOCAL))
        part = pd.DataFrame(
            {
                "day": day_idx,
                "time_local": parsed_local,
                "time_utc": [to_utc(dt_obj) for dt_obj in parsed_local],
                "solar_current_a": pd.to_numeric(df["Solar[A]"], errors="coerce"),
                "battery_current_a": pd.to_numeric(df["Battery[A]"], errors="coerce"),
                "battery_voltage_v": pd.to_numeric(df["Main_Volt[V]"], errors="coerce"),
                "solar_power_w_obs": pd.to_numeric(df["Solar_Watt[W]"], errors="coerce"),
                "battery_power_w_obs": pd.to_numeric(df["Battery_Watt[W]"], errors="coerce"),
                "sub_voltage_v": pd.to_numeric(df["Sub_Volt[V]"], errors="coerce"),
                "speed_kmh": pd.to_numeric(df["Speed[kmh]"], errors="coerce"),
            }
        )
        part["dt_sec"] = part["time_local"].diff().dt.total_seconds().fillna(5.0)
        part["dt_sec"] = part["dt_sec"].clip(lower=1.0, upper=10.0)
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)
    out = out.sort_values("time_local").reset_index(drop=True)
    return out


def apply_distance_reconstruction(log_df: pd.DataFrame, anchors: List[dict]) -> pd.DataFrame:
    log_df = log_df.copy()
    log_df["s_km"] = np.nan
    for day_idx, day_df in log_df.groupby("day", sort=False):
        mask_day = log_df["day"] == day_idx
        day_idxes = np.flatnonzero(mask_day.to_numpy())
        times_ns = series_timestamp_ns(day_df["time_local"])
        step_km = day_df["speed_kmh"].fillna(0.0).clip(lower=0.0).to_numpy() * day_df["dt_sec"].to_numpy() / 3600.0
        day_anchors = [a for a in anchors if a["ts_local"].date() == day_df["time_local"].iloc[0].date()]
        if len(day_anchors) < 2:
            raise ValueError(f"not enough anchors for day {day_idx}")
        dist = np.full(len(day_df), np.nan)
        for seg_a, seg_b in zip(day_anchors[:-1], day_anchors[1:]):
            seg_a_ns = timestamp_ns(seg_a["ts_local"])
            seg_b_ns = timestamp_ns(seg_b["ts_local"])
            idx = np.where((times_ns >= seg_a_ns) & (times_ns <= seg_b_ns))[0]
            if idx.size == 0:
                continue
            d0 = float(seg_a["s_km"])
            d1 = float(seg_b["s_km"])
            if abs(d1 - d0) <= 1.0e-9:
                dist[idx] = d0
                continue
            local_steps = step_km[idx]
            progress = np.cumsum(np.r_[0.0, local_steps[:-1]])
            total = float(progress[-1] + local_steps[-1]) if local_steps.size else 0.0
            if total <= 1.0e-9:
                weights = np.linspace(0.0, 1.0, idx.size)
            else:
                weights = progress / total
            dist[idx] = d0 + weights * (d1 - d0)
        for anchor in day_anchors:
            anchor_ns = timestamp_ns(anchor["ts_local"])
            nearest = int(np.argmin(np.abs(times_ns - anchor_ns)))
            dist[nearest] = float(anchor["s_km"])
        dist = pd.Series(dist).interpolate(limit_direction="both").ffill().bfill().to_numpy()
        log_df.loc[day_idxes, "s_km"] = dist
    return log_df


def load_route_dem() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dem = robust_read_csv(DEM_CSV).copy()
    dem["dist_km"] = pd.to_numeric(dem["distance_m"], errors="coerce") / 1000.0
    dem["lat"] = pd.to_numeric(dem["lat"], errors="coerce")
    dem["lon"] = pd.to_numeric(dem["lon"], errors="coerce")
    dem["elev_m"] = pd.to_numeric(dem["elev_dem_m"], errors="coerce")
    dem["slope_pct"] = pd.to_numeric(dem["grade_smoothed_pct"], errors="coerce").fillna(
        pd.to_numeric(dem["grade_raw_pct"], errors="coerce")
    )
    # Keep the source elevation beside the derived grade so later identification
    # can test DEM smoothing without inventing a vehicle-force coefficient.
    route_profile = dem[["dist_km", "elev_m", "slope_pct"]].copy()
    route_profile["headwind_ms"] = 0.0
    route_waypoints = dem.iloc[::100, :][["dist_km", "lat", "lon", "elev_m"]].copy()
    route_waypoints = pd.concat([route_waypoints, dem.iloc[[-1]][["dist_km", "lat", "lon", "elev_m"]]], ignore_index=True)
    return dem, route_profile, route_waypoints


def attach_route_geometry(log_df: pd.DataFrame, dem: pd.DataFrame) -> pd.DataFrame:
    log_df = log_df.copy()
    route_df = dem[["dist_km", "lat", "lon", "elev_m", "slope_pct"]].dropna().sort_values("dist_km").copy()
    dist_grid = route_df["dist_km"].to_numpy(dtype=float)
    lat_grid = route_df["lat"].to_numpy(dtype=float)
    lon_grid = route_df["lon"].to_numpy(dtype=float)
    elev_grid = route_df["elev_m"].to_numpy(dtype=float)
    slope_grid = route_df["slope_pct"].to_numpy(dtype=float)
    s_query = log_df["s_km"].to_numpy(dtype=float)

    lat_rad = np.radians(lat_grid)
    lon_rad = np.radians(lon_grid)
    dlon = lon_rad[1:] - lon_rad[:-1]
    y = np.sin(dlon) * np.cos(lat_rad[1:])
    x = np.cos(lat_rad[:-1]) * np.sin(lat_rad[1:]) - np.sin(lat_rad[:-1]) * np.cos(lat_rad[1:]) * np.cos(dlon)
    seg_heading = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
    heading_grid = np.empty_like(lat_grid)
    if len(seg_heading) == 0:
        heading_grid[:] = 0.0
    elif len(seg_heading) == 1:
        heading_grid[:] = seg_heading[0]
    else:
        heading_grid[0] = seg_heading[0]
        heading_grid[-1] = seg_heading[-1]
        heading_grid[1:-1] = 0.5 * (seg_heading[:-1] + seg_heading[1:])

    log_df["lat"] = np.interp(s_query, dist_grid, lat_grid)
    log_df["lon"] = np.interp(s_query, dist_grid, lon_grid)
    log_df["alt_m"] = np.interp(s_query, dist_grid, elev_grid)
    log_df["slope_pct"] = np.interp(s_query, dist_grid, slope_grid)
    log_df["route_heading_deg"] = np.interp(s_query, dist_grid, heading_grid)
    return log_df


def apply_exclusion_flags(log_df: pd.DataFrame) -> pd.DataFrame:
    log_df = log_df.copy()
    log_df["exclude_power_fit"] = False
    log_df["exclude_voltage_fit"] = False
    log_df["exclude_weather_fit"] = False
    log_df["exclude_reason"] = ""
    for interval in EXCLUDE_INTERVALS:
        start = local_dt(interval["start_local"])
        end = local_dt(interval["end_local"])
        mask = (log_df["time_local"] >= start) & (log_df["time_local"] <= end)
        if not mask.any():
            continue
        if interval.get("exclude_power_fit", False):
            log_df.loc[mask, "exclude_power_fit"] = True
        if interval.get("exclude_voltage_fit", False):
            log_df.loc[mask, "exclude_voltage_fit"] = True
        if interval.get("exclude_weather_fit", False):
            log_df.loc[mask, "exclude_weather_fit"] = True
        append_reason(log_df, mask, interval["reason"])
    invalid_voltage = (~np.isfinite(log_df["battery_voltage_v"])) | (log_df["battery_voltage_v"] <= INVALID_PACK_VOLTAGE_MIN_V)
    if invalid_voltage.any():
        log_df.loc[invalid_voltage, "exclude_power_fit"] = True
        log_df.loc[invalid_voltage, "exclude_voltage_fit"] = True
        append_reason(log_df, invalid_voltage, "invalid_pack_voltage_sensor")
    return log_df


def _fetch_json(url: str, timeout_sec: float = 60.0, retries: int = 3) -> Dict:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "solarcar-bwsc2025-fit/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as res:
                return json.loads(res.read().decode("utf-8"))
        except Exception as exc:  # pragma: no cover - network retry path
            last_exc = exc
            if attempt + 1 >= retries:
                break
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch json after {retries} attempts: {url}") from last_exc


def archive_url(latitude, longitude, start_date: str, end_date: str) -> str:
    if isinstance(latitude, (list, tuple, np.ndarray)):
        lat_text = ",".join(f"{float(v):.6f}" for v in latitude)
    else:
        lat_text = f"{float(latitude):.6f}"
    if isinstance(longitude, (list, tuple, np.ndarray)):
        lon_text = ",".join(f"{float(v):.6f}" for v in longitude)
    else:
        lon_text = f"{float(longitude):.6f}"
    params = {
        "latitude": lat_text,
        "longitude": lon_text,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "GMT",
        "wind_speed_unit": "ms",
        "hourly": (
            "temperature_2m,shortwave_radiation_instant,direct_normal_irradiance_instant,"
            "diffuse_radiation_instant,direct_radiation_instant,wind_speed_10m,wind_direction_10m"
        ),
    }
    return OPENMETEO_ARCHIVE_URL + "?" + urllib.parse.urlencode(params)


def meteorological_headwind_ms(wind_speed_ms: float, wind_from_deg: float, heading_deg: float) -> float:
    if not math.isfinite(wind_speed_ms):
        return 0.0
    delta = math.radians((float(wind_from_deg) - float(heading_deg) + 180.0) % 360.0 - 180.0)
    return float(wind_speed_ms) * math.cos(delta)


def fetch_route_weather_cache(
    dem: pd.DataFrame,
    cache_csv: Path,
    start_date: str,
    end_date: str,
    *,
    max_s_km: float | None = None,
    include_bwsc2025_event_anchors: bool = True,
) -> pd.DataFrame:
    sample_limit_km = float(max_s_km if max_s_km is not None else pd.to_numeric(dem["dist_km"], errors="coerce").max())
    required_weather_columns = {
        "weather_cache_schema_version",
        "radiation_temporal_semantics",
        "GHI_archive",
        "DNI_archive",
        "DHI_archive",
        "BHI_archive",
        "Tamb_archive_C",
        "headwind_archive_ms",
    }
    if cache_csv.exists():
        cached = pd.read_csv(cache_csv, parse_dates=["time_utc"])
        cached["time_utc"] = pd.to_datetime(cached["time_utc"], format="mixed", utc=True)
        cached_max_s = float(pd.to_numeric(cached.get("s_km"), errors="coerce").max()) if "s_km" in cached.columns else -1.0
        cached_max_date = cached["time_utc"].max().date().isoformat() if "time_utc" in cached.columns and not cached.empty else ""
        cache_schema_ok = required_weather_columns.issubset(cached.columns) and bool(
            len(cached)
            and pd.to_numeric(cached["weather_cache_schema_version"], errors="coerce")
            .eq(WEATHER_CACHE_SCHEMA_VERSION)
            .all()
        )
        if cache_schema_ok and cached_max_s + 1.0 >= sample_limit_km and cached_max_date >= end_date:
            return cached
    anchor_samples = []
    if include_bwsc2025_event_anchors:
        anchor_samples = [
            round(float(a["s_km"]), 1)
            for a in load_event_anchors()
            if 0.0 <= float(a["s_km"]) <= sample_limit_km
        ]
    sample_ds = sorted(
        set(
            [round(x, 1) for x in np.arange(0.0, sample_limit_km + 1.0, WEATHER_SAMPLE_STEP_KM)]
            + [round(sample_limit_km, 3)]
            + anchor_samples
        )
    )
    rows: List[dict] = []
    sample_points = []
    route_lookup = dem[["dist_km", "lat", "lon"]]
    for s_km in sample_ds:
        lat, lon = interpolate_route(route_lookup, s_km)
        heading = interpolate_route_heading(route_lookup, s_km, span_km=0.5)
        sample_points.append({"s_km": float(s_km), "lat": float(lat), "lon": float(lon), "heading": float(heading)})

    for start in range(0, len(sample_points), WEATHER_BATCH_SIZE):
        batch = sample_points[start : start + WEATHER_BATCH_SIZE]
        payload = _fetch_json(
            archive_url(
                [row["lat"] for row in batch],
                [row["lon"] for row in batch],
                start_date,
                end_date,
            )
        )
        payload_list = payload if isinstance(payload, list) else [payload]
        for meta, point_payload in zip(batch, payload_list):
            hourly = point_payload.get("hourly", {})
            times = hourly.get("time", []) or []
            ghi = hourly.get("shortwave_radiation_instant", []) or []
            dni = hourly.get("direct_normal_irradiance_instant", []) or [float("nan")] * len(times)
            dhi = hourly.get("diffuse_radiation_instant", []) or [float("nan")] * len(times)
            bhi = hourly.get("direct_radiation_instant", []) or [float("nan")] * len(times)
            tamb = hourly.get("temperature_2m", []) or []
            ws = hourly.get("wind_speed_10m", []) or hourly.get("windspeed_10m", []) or []
            wd = hourly.get("wind_direction_10m", []) or hourly.get("winddirection_10m", []) or []
            for ts_text, ghi_v, dni_v, dhi_v, bhi_v, tamb_v, ws_v, wd_v in zip(
                times, ghi, dni, dhi, bhi, tamb, ws, wd
            ):
                ts_utc = datetime.fromisoformat(ts_text).replace(tzinfo=timezone.utc)
                rows.append(
                    {
                        "time_utc": ts_utc,
                        "weather_cache_schema_version": WEATHER_CACHE_SCHEMA_VERSION,
                        "radiation_temporal_semantics": "instant_at_timestamp",
                        "weather_api_model": "openmeteo_best_match_reanalysis",
                        "s_km": meta["s_km"],
                        "lat": meta["lat"],
                        "lon": meta["lon"],
                        "route_heading_deg": meta["heading"],
                        "GHI_archive": float(ghi_v or 0.0),
                        "DNI_archive": float(dni_v or 0.0),
                        "DHI_archive": float(dhi_v or 0.0),
                        "BHI_archive": float(bhi_v or 0.0),
                        "Tamb_archive_C": float(tamb_v or 0.0),
                        "wind_speed_ms": float(ws_v or 0.0),
                        "wind_dir_deg": float(wd_v or 0.0),
                        "headwind_archive_ms": meteorological_headwind_ms(float(ws_v or 0.0), float(wd_v or 0.0), meta["heading"]),
                    }
                )
    out = pd.DataFrame(rows).sort_values(["time_utc", "s_km"]).reset_index(drop=True)
    ensure_dir(cache_csv.parent)
    out.to_csv(cache_csv, index=False)
    return out


def build_weather_interpolators(weather_df: pd.DataFrame) -> Dict[str, RegularGridInterpolator]:
    time_grid = np.array(sorted(series_timestamp_s(weather_df["time_utc"].drop_duplicates())), dtype=float)
    s_grid = np.array(sorted(weather_df["s_km"].drop_duplicates()), dtype=float)
    interpolators = {}
    for col in (
        "GHI_archive",
        "DNI_archive",
        "DHI_archive",
        "BHI_archive",
        "Tamb_archive_C",
        "headwind_archive_ms",
        "wind_speed_ms",
        "wind_dir_deg",
    ):
        if col not in weather_df.columns:
            continue
        pivot = (
            weather_df.assign(time_key=series_timestamp_s(weather_df["time_utc"]))
            .pivot(index="time_key", columns="s_km", values=col)
            .reindex(index=time_grid, columns=s_grid)
            .interpolate(axis=0, limit_direction="both")
            .interpolate(axis=1, limit_direction="both")
            .ffill()
            .bfill()
        )
        interpolators[col] = RegularGridInterpolator((time_grid, s_grid), pivot.to_numpy(dtype=float), bounds_error=False, fill_value=None)
    interpolators["time_grid"] = time_grid
    interpolators["s_grid"] = s_grid
    return interpolators


def attach_archive_weather(log_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    log_df = log_df.copy()
    interps = build_weather_interpolators(weather_df)
    query = np.column_stack(
        [
            series_timestamp_s(log_df["time_utc"]),
            log_df["s_km"].to_numpy(dtype=float),
        ]
    )
    for col in (
        "GHI_archive",
        "DNI_archive",
        "DHI_archive",
        "BHI_archive",
        "Tamb_archive_C",
        "headwind_archive_ms",
        "wind_speed_ms",
        "wind_dir_deg",
    ):
        if col in interps:
            log_df[col] = interps[col](query)
    return log_df


def load_reference_loaded_voltage_curve() -> pd.DataFrame:
    df = read_excel_any(BATTERY_OCV_XLSX, sheet_name=0)
    soc_col = find_column(df.columns, "soc")
    pack_col = find_column(df.columns, "25", "25セル", "pack")
    work = pd.DataFrame(
        {
            "soc": pd.to_numeric(df[soc_col], errors="coerce") / 100.0,
            "loaded_pack_v": pd.to_numeric(df[pack_col], errors="coerce"),
        }
    ).dropna()
    work = work[(work["soc"] >= 0.0) & (work["soc"] <= 1.0)].sort_values("soc").drop_duplicates("soc")
    return work.reset_index(drop=True)


def reference_map_grids(base_cfg: dict, *, base_dir: Path | None = None) -> Dict[str, pd.DataFrame]:
    pth = base_cfg.get("paths", {})
    base_dir = SRC_PACKAGE if base_dir is None else Path(base_dir)
    refs = {}
    for key in ("drive_map_eco", "drive_map_power", "panel_eff_map", "mppt_eff_map", "rint_map"):
        raw = Path(str(pth[key]))
        map_path = raw if raw.is_absolute() else (base_dir / raw).resolve()
        refs[key] = pd.read_csv(map_path, index_col=0)
    return refs


def _load_verified_battery_ecm_summary(summary_json: Path) -> dict:
    if not summary_json.is_file():
        raise ValueError(
            "battery ECM identification summary is missing; a fixed DC-resistance prior "
            "cannot substitute for independent rested pulse evidence"
        )
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    if not bool(summary.get("gate_pass", False)):
        raise ValueError("battery ECM physical-evidence gate did not pass")
    if bool(summary.get("fixed_cell_resistance_prior_used", True)):
        raise ValueError("battery ECM summary used a forbidden fixed cell-resistance prior")
    if bool(summary.get("loaded_voltage_slope_used_as_r0", True)):
        raise ValueError("battery ECM summary used loaded-voltage slope as R0")
    return summary


def build_grounded_ocv_curve(
    out_csv: Path,
    *,
    identified_ocv_csv: Path | None = None,
    identification_summary_json: Path | None = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if identified_ocv_csv is None or identification_summary_json is None:
        raise ValueError(
            "OCV cannot be reconstructed from the single-current loaded discharge curve. "
            "Provide an independently identified rested OCV CSV and a passing battery ECM summary."
        )
    summary_json = Path(identification_summary_json)
    ecm_summary = _load_verified_battery_ecm_summary(summary_json)
    identified_ocv_csv = Path(identified_ocv_csv)
    ocv_df = pd.read_csv(identified_ocv_csv)
    if not {"soc", "ocv_v"}.issubset(ocv_df.columns):
        raise ValueError("identified OCV CSV must contain soc and ocv_v")
    ocv_df = ocv_df[["soc", "ocv_v"]].apply(pd.to_numeric, errors="coerce").dropna()
    ocv_df = ocv_df.sort_values("soc").drop_duplicates("soc")
    if len(ocv_df) < 6 or not ocv_df["soc"].between(0.0, 1.0).all():
        raise ValueError("identified OCV curve has insufficient or invalid support")
    if np.any(np.diff(ocv_df["ocv_v"].to_numpy(dtype=float)) < -1.0e-9):
        raise ValueError("identified rested OCV must be non-decreasing in SoC")
    ensure_dir(out_csv.parent)
    ocv_df.to_csv(out_csv, index=False)
    summary = {
        "source_csv": str(identified_ocv_csv),
        "identification_summary_json": str(summary_json),
        "source_sha256": ecm_summary.get("source_sha256", {}),
        "method": "independent-SoC long-rest voltage with monotone held-out validation",
        "fixed_cell_resistance_prior_used": False,
        "loaded_voltage_slope_used_for_rint": False,
        "physical_evidence_gate_pass": True,
    }
    return ocv_df, summary


def build_grounded_rint_map(
    ocv_df: pd.DataFrame,
    out_csv: Path,
    soc_grid: np.ndarray,
    temp_grid: np.ndarray,
    *,
    identified_r0_csv: Path | None = None,
    identification_summary_json: Path | None = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    del ocv_df
    if identified_r0_csv is None or identification_summary_json is None:
        raise ValueError(
            "R0 cannot be assigned from a fixed 40 mOhm/cell prior. Provide a passing "
            "pack-level rested pulse identification."
        )
    summary_json = Path(identification_summary_json)
    ecm_summary = _load_verified_battery_ecm_summary(summary_json)
    source = pd.read_csv(identified_r0_csv, index_col=0)
    source.index = pd.to_numeric(source.index, errors="coerce")
    source.columns = pd.to_numeric(source.columns, errors="coerce")
    source = source.sort_index().sort_index(axis=1)
    if source.isna().any().any() or (source.to_numpy(dtype=float) <= 0.0).any():
        raise ValueError("identified R0,total map must contain finite positive resistance")
    soc_values = np.asarray(soc_grid, dtype=float)
    temp_values = np.asarray(temp_grid, dtype=float)
    source_soc = source.columns.to_numpy(dtype=float)
    source_temp = source.index.to_numpy(dtype=float)
    by_soc = np.vstack(
        [np.interp(soc_values, source_soc, row) for row in source.to_numpy(dtype=float)]
    )
    r_map = np.column_stack(
        [np.interp(temp_values, source_temp, by_soc[:, idx]) for idx in range(len(soc_values))]
    )
    rint_df = pd.DataFrame(r_map, index=temp_values, columns=soc_values)
    ensure_dir(out_csv.parent)
    rint_df.to_csv(out_csv)
    summary = {
        "source_csv": str(identified_r0_csv),
        "identification_summary_json": str(summary_json),
        "source_sha256": ecm_summary.get("source_sha256", {}),
        "method": "pack-level instantaneous R0,total from sub-second rested current steps; positive smooth surface with held-out validation",
        "cell_ac_impedance_ohm_product_spec": BATTERY_CELL_AC_IMPEDANCE_OHM,
        "fixed_cell_dc_resistance_prior_used": False,
        "resistance_definition": "pack two-terminal instantaneous total resistance",
        "cell_and_wiring_decomposition_claimed": False,
        "loaded_voltage_slope_used": False,
        "capacity_temperature_curve_used_as_dcir": False,
        "physical_evidence_gate_pass": True,
    }
    return rint_df, summary


def load_motor_sheet_samples(sheet_name: str) -> pd.DataFrame:
    df = read_excel_any(MOTOR_DYNO_XLSX, sheet_name=sheet_name, header=None)
    cols = list(range(3, df.shape[1]))
    speed_kmh = pd.to_numeric(df.iloc[13, cols], errors="coerce")
    torque_nm = pd.to_numeric(df.iloc[18, cols], errors="coerce")
    eff_pct = pd.to_numeric(df.iloc[20, cols], errors="coerce")
    work = pd.DataFrame(
        {
            "v_ms": speed_kmh / 3.6,
            "tau_nm": torque_nm.abs(),
            "eff": eff_pct / 100.0,
            "sheet": sheet_name,
        }
    ).dropna()
    work = work[(work["v_ms"] > 0.0) & (work["tau_nm"] >= 0.0) & (work["eff"] > 0.0)]
    work = work.groupby(["v_ms", "tau_nm", "sheet"], as_index=False)["eff"].mean()
    return work


def build_grounded_drive_family(
    out_dir: Path,
    ref_df: pd.DataFrame,
    *,
    eco_sheets: Tuple[str, ...],
    power_sheets: Tuple[str, ...],
) -> Tuple[Dict[str, Path], Dict[str, object]]:
    v_grid = ref_df.index.to_numpy(dtype=float)
    tau_grid = ref_df.columns.to_numpy(dtype=float)
    eco_samples = pd.concat([load_motor_sheet_samples(name) for name in eco_sheets], ignore_index=True)
    power_samples = pd.concat([load_motor_sheet_samples(name) for name in power_sheets], ignore_index=True)
    eco_map = interpolate_to_reference_grid(eco_samples, v_grid, tau_grid, x_col="v_ms", y_col="tau_nm", value_col="eff", lower=0.45, upper=0.99)
    power_map = interpolate_to_reference_grid(power_samples, v_grid, tau_grid, x_col="v_ms", y_col="tau_nm", value_col="eff", lower=0.45, upper=0.99)
    default_map = np.clip(0.5 * (eco_map + power_map), 0.45, 0.99)
    regen_eco = np.clip(REGEN_FROM_DRIVE_SCALE * eco_map - 0.02 * np.exp(-tau_grid[None, :] / 10.0), 0.35, 0.93)
    regen_power = np.clip(REGEN_FROM_DRIVE_SCALE * power_map - 0.02 * np.exp(-tau_grid[None, :] / 10.0), 0.35, 0.93)
    regen_default = np.clip(0.5 * (regen_eco + regen_power), 0.35, 0.93)
    assets = {
        "drive_map_eco": write_map_csv(v_grid, tau_grid, eco_map, out_dir / "drive_eff_map_eco.csv"),
        "drive_map_power": write_map_csv(v_grid, tau_grid, power_map, out_dir / "drive_eff_map_power.csv"),
        "drive_eff_map": write_map_csv(v_grid, tau_grid, default_map, out_dir / "drive_eff_map.csv"),
        "regen_map_eco": write_map_csv(v_grid, tau_grid, regen_eco, out_dir / "regen_eff_map_eco.csv"),
        "regen_map_power": write_map_csv(v_grid, tau_grid, regen_power, out_dir / "regen_eff_map_power.csv"),
        "regen_eff_map": write_map_csv(v_grid, tau_grid, regen_default, out_dir / "regen_eff_map.csv"),
    }
    summary = {
        "source_xlsx": str(MOTOR_DYNO_XLSX),
        "eco_sheets": list(eco_sheets),
        "power_sheets": list(power_sheets),
        "method": "Measured total efficiency rows eta_t(%) = motor mechanical output Pm / controller DC input Pin were scattered-interpolated over the reference v-tau grid; regen was derived from drive efficiency with charge-side loss.",
        "efficiency_basis": "controller_dc_input_to_motor_mechanical_output",
        "includes_motor_controller_loss": True,
        "required_runtime_inverter_eta": 1.0,
        "eco_sample_count": int(len(eco_samples)),
        "power_sample_count": int(len(power_samples)),
    }
    return assets, summary


def build_grounded_panel_map(ref_df: pd.DataFrame, out_csv: Path) -> Tuple[Path, Dict[str, object]]:
    ghi_grid = ref_df.index.to_numpy(dtype=float)
    temp_grid = ref_df.columns.to_numpy(dtype=float)
    z = np.zeros((len(ghi_grid), len(temp_grid)), dtype=float)
    for i, ghi in enumerate(ghi_grid):
        if ghi <= 0.0:
            z[i, :] = 0.0
            continue
        irradiance_factor = 0.92 + 0.08 * min(float(ghi) / 400.0, 1.0)
        for j, temp_c in enumerate(temp_grid):
            z[i, j] = max(0.0, PANEL_BARE_EFF_REF * irradiance_factor * (1.0 + PANEL_TEMP_COEFF_PER_C * (float(temp_c) - 25.0)))
    return write_map_csv(ghi_grid, temp_grid, z, out_csv), {
        "source_panel_spec_pdf": str(PANEL_SPEC_PDF),
        "source_real_condition_pdf": str(PANEL_REAL_CONDITION_PDF),
        "method": "Bare-cell STC efficiency and temperature coefficient from the panel documents, with a mild low-irradiance factor.",
        "eta_ref": PANEL_BARE_EFF_REF,
        "temp_coeff_per_c": PANEL_TEMP_COEFF_PER_C,
    }


def build_grounded_mppt_map(ref_panel_df: pd.DataFrame, out_csv: Path, *, pv_area_m2: float) -> Tuple[Path, Dict[str, object]]:
    ghi_grid = ref_panel_df.index.to_numpy(dtype=float)
    temp_grid = ref_panel_df.columns.to_numpy(dtype=float)
    z = np.zeros((len(ghi_grid), len(temp_grid)), dtype=float)
    for i, ghi in enumerate(ghi_grid):
        for j, temp_c in enumerate(temp_grid):
            if ghi <= 0.0:
                z[i, j] = 0.0
                continue
            eta_panel = max(0.0, PANEL_BARE_EFF_REF * (1.0 + PANEL_TEMP_COEFF_PER_C * (float(temp_c) - 25.0)))
            p_in = max(1.0, eta_panel * float(pv_area_m2) * float(ghi))
            self_loss_factor = 1.0 - MPPT_SELF_POWER_W / p_in
            temp_penalty = 1.0 - 0.00035 * max(float(temp_c) - 25.0, 0.0)
            low_power_penalty = 1.0 - 0.012 * math.exp(-p_in / 140.0)
            z[i, j] = float(np.clip(MPPT_BASE_EFF * self_loss_factor * temp_penalty * low_power_penalty, 0.90, 0.985))
    return write_map_csv(ghi_grid, temp_grid, z, out_csv), {
        "source_mppt_manual_pdf": str(MPPT_MANUAL_PDF),
        "source_real_condition_pdf": str(PANEL_REAL_CONDITION_PDF),
        "method": "Base MPPT efficiency from the documented 3% conversion loss, with 2 W self-consumption and a small low-power/high-temperature penalty.",
        "base_eff": MPPT_BASE_EFF,
        "self_power_w": MPPT_SELF_POWER_W,
    }


def build_grounded_map_assets(
    base_cfg: dict,
    out_dir: Path,
    *,
    pv_area_m2: float,
    base_dir: Path | None = None,
) -> Tuple[Dict[str, Path], Dict[str, object]]:
    ensure_dir(out_dir)
    base_dir = SRC_PACKAGE if base_dir is None else Path(base_dir)
    identification_cfg = base_cfg.get("identification", {}) if isinstance(base_cfg, dict) else {}
    battery_ecm_cfg = identification_cfg.get("battery_ecm", {}) if isinstance(identification_cfg, dict) else {}
    if not isinstance(battery_ecm_cfg, dict):
        battery_ecm_cfg = {}

    def resolve_ecm_path(key: str) -> Path | None:
        raw = str(battery_ecm_cfg.get(key, "") or "").strip()
        if not raw:
            return None
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()

    ecm_summary_json = resolve_ecm_path("summary_json")
    identified_ocv_csv = resolve_ecm_path("ocv_csv")
    identified_r0_csv = resolve_ecm_path("r0_total_csv")
    identified_r1_csv = resolve_ecm_path("r1_csv")
    identified_tau_csv = resolve_ecm_path("tau_csv")
    refs = reference_map_grids(base_cfg, base_dir=base_dir)
    ocv_df, ocv_summary = build_grounded_ocv_curve(
        out_dir / "ocv_soc_curve.csv",
        identified_ocv_csv=identified_ocv_csv,
        identification_summary_json=ecm_summary_json,
    )
    rint_df, rint_summary = build_grounded_rint_map(
        ocv_df,
        out_dir / "Rint_T_by_soc_grounded.csv",
        refs["rint_map"].columns.to_numpy(dtype=float),
        refs["rint_map"].index.to_numpy(dtype=float),
        identified_r0_csv=identified_r0_csv,
        identification_summary_json=ecm_summary_json,
    )
    drive_assets, drive_summary = build_grounded_drive_family(
        out_dir,
        refs["drive_map_eco"],
        eco_sheets=("ECO_LO", "ECO_HI"),
        power_sheets=("PWM_LO", "PWM_HI"),
    )
    panel_map_path, panel_summary = build_grounded_panel_map(refs["panel_eff_map"], out_dir / "panel_eff_map.csv")
    mppt_map_path, mppt_summary = build_grounded_mppt_map(refs["mppt_eff_map"], out_dir / "mppt_eff_map.csv", pv_area_m2=float(pv_area_m2))
    assets = dict(drive_assets)
    assets["panel_eff_map"] = panel_map_path
    assets["mppt_eff_map"] = mppt_map_path
    assets["rint_map"] = out_dir / "Rint_T_by_soc_grounded.csv"
    assets["ocv_soc_map"] = out_dir / "ocv_soc_curve.csv"
    for key, source, filename in (
        ("r1_map", identified_r1_csv, "R1_T_by_soc_identified.csv"),
        ("tau_map", identified_tau_csv, "tau_T_by_soc_identified.csv"),
    ):
        if source is None or not source.is_file():
            raise ValueError(f"passing battery ECM assets require {key}")
        frame = pd.read_csv(source, index_col=0)
        if frame.isna().any().any() or (frame.to_numpy(dtype=float) <= 0.0).any():
            raise ValueError(f"{key} must contain finite positive values")
        destination = out_dir / filename
        frame.to_csv(destination)
        assets[key] = destination
    summary = {
        "battery_ocv": ocv_summary,
        "battery_rint": rint_summary,
        "drive_regen": drive_summary,
        "panel": panel_summary,
        "mppt": mppt_summary,
    }
    summary_path = out_dir / "grounded_map_sources.yaml"
    with summary_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(summary, f, sort_keys=False, allow_unicode=True)
    summary["summary_yaml"] = str(summary_path)
    return assets, summary


def base_model_from_public_profile(
    *,
    fixed_mass_kg: float | None = None,
    map_overrides: Dict[str, Path] | None = None,
) -> Tuple[dict, SolarCarModel]:
    profile_yaml = SRC_PACKAGE / "profile.yaml"
    with profile_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    pth = cfg.get("paths", {})
    mdl = cfg.get("model", {})
    params = Params(
        dt=float(cfg.get("mpc", {}).get("dt", 600.0)),
        rho=float(mdl.get("rho", 1.18)),
        air_density_mode=str(mdl.get("air_density_mode", "constant")),
        air_density_reference_pressure_pa=float(
            mdl.get("air_density_reference_pressure_pa", 101325.0)
        ),
        CdA=float(mdl.get("CdA", 0.093)),
        Crr=float(mdl.get("Crr", 0.005)),
        Crr_per_wheel=float(mdl.get("Crr_per_wheel", 0.0)),
        m=float(fixed_mass_kg if fixed_mass_kg is not None else mdl.get("m", 224.0)),
        P_aux=float(mdl.get("P_aux", 8.0)),
        gear_eta=float(mdl.get("gear_eta", 1.0)),
        gear_ratio=float(mdl.get("gear_ratio", 1.0)),
        wheel_radius=float(mdl.get("wheel_radius", 0.2786)),
        wheel_count=int(mdl.get("wheel_count", 3)),
        driven_wheel_count=int(mdl.get("driven_wheel_count", mdl.get("wheel_count", 1))),
        motor_count=int(mdl.get("motor_count", 1)),
        motor_type=str(mdl.get("motor_type", "inwheel")),
        inverter_eta=float(mdl.get("inverter_eta", 0.98)),
        pv_area=float(mdl.get("pv_area", 6.0)),
        pv_eta_ref=float(mdl.get("pv_eta_ref", 0.24)),
        pv_mu_p=float(mdl.get("pv_mu_p", -0.0045)),
        mppt_eta=float(mdl.get("mppt_eta", 0.95)),
        panel_gain=float(mdl.get("panel_gain", 1.0)),
        E_nom_Wh=float(mdl.get("E_nom_Wh", 3055.0)),
        V_min=float(mdl.get("V_min", 75.0)),
        V_max=float(mdl.get("V_max", 108.75)),
        I_max=float(mdl.get("I_max", 40.0)),
        I_chg_min=float(mdl.get("I_chg_min", -16.5)),
        T_min=float(mdl.get("T_min", -20.0)),
        T_max=float(mdl.get("T_max", 60.0)),
        soc_min=float(mdl.get("soc_min", 0.2)),
        soc_max=float(mdl.get("soc_max", 0.98)),
        grade_scale=float(mdl.get("grade_scale", 1.0)),
        drive_eff_scale=float(mdl.get("drive_eff_scale", 1.0)),
        regen_eff_scale=float(mdl.get("regen_eff_scale", mdl.get("drive_eff_scale", 1.0))),
        regen_utilization=float(mdl.get("regen_utilization", 1.0)),
        rint_scale=float(mdl.get("rint_scale", 1.0)),
        rint_physical_min_ohm=float(mdl.get("rint_physical_min_ohm", 0.0)),
        rint_physical_max_ohm=float(mdl.get("rint_physical_max_ohm", 0.0)),
        r_line_ohm=float(mdl.get("r_line_ohm", 0.01)),
        eta_charge=float(mdl.get("eta_charge", 1.0)),
    )

    def src(rel_key: str) -> str:
        if map_overrides and rel_key in map_overrides:
            return os.fspath(Path(map_overrides[rel_key]).resolve())
        raw = str(pth.get(rel_key, "") or "").strip()
        if not raw:
            return ""
        return str((SRC_PACKAGE / raw).resolve())

    model = SolarCarModel(
        src("drive_eff_map"),
        src("regen_eff_map"),
        src("rint_map"),
        params=params,
        panel_eff_map_path=src("panel_eff_map"),
        mppt_eff_map_path=src("mppt_eff_map"),
        drive_map_eco_path=src("drive_map_eco"),
        drive_map_power_path=src("drive_map_power"),
        regen_map_eco_path=src("regen_map_eco"),
        regen_map_power_path=src("regen_map_power"),
        ocv_soc_map_path=src("ocv_soc_map"),
        r1_map_path=src("r1_map"),
        tau_map_path=src("tau_map"),
    )
    return cfg, model


def soc_fit_upper_bound(base_model: SolarCarModel) -> float:
    return float(np.clip(base_model.p.soc_max, 0.80, 1.0))


def soft_soc_upper_bound(base_model: SolarCarModel) -> float:
    return float(min(1.02, soc_fit_upper_bound(base_model) + 0.01))


def fitted_pv_power(base_model: SolarCarModel, base_power_w, panel_gain: float) -> np.ndarray:
    """Apply the fitted array gain before the declared aggregate MPPT limit."""
    unlimited = float(panel_gain) * np.asarray(base_power_w, dtype=float)
    params = getattr(base_model, "p", None)
    limit_w = max(0.0, float(getattr(params, "pv_power_limit_w", 0.0)))
    return np.minimum(unlimited, limit_w) if limit_w > 0.0 else unlimited


def base_pv_power_unlimited(base_model: SolarCarModel, irradiance_wm2: float, tcell_c: float) -> float:
    """Return map-based PV power before the aggregate hardware ceiling."""
    balance = getattr(base_model, "pv_balance", None)
    if callable(balance):
        values = balance(irradiance_wm2, tcell_c)
        if isinstance(values, dict) and "P_pv_unlimited" in values:
            return float(values["P_pv_unlimited"])
    return float(base_model.pv_power_mppt(irradiance_wm2, tcell_c))


def fit_pv_parameters(
    log_df: pd.DataFrame,
    base_model: SolarCarModel,
    *,
    irradiance_source: str = "GHI_archive",
    operating_state: str = "moving",
    min_speed_kmh: float = 12.0,
) -> PvFitResult:
    """Fit the physical PV chain without feeding observed PV back as irradiance.

    ``GHI_effective`` is reconstructed from the target PV signal and is therefore
    valid only as a diagnostic nowcast.  The default identification and all
    end-to-end validation deliberately use independent archive irradiance.
    """
    work = log_df.copy()
    work["solar_power_w_obs"] = work["solar_power_w_obs"].clip(lower=0.0)
    if irradiance_source not in work.columns:
        raise ValueError(f"PV irradiance source is missing: {irradiance_source}")
    if operating_state not in {"moving", "stopped", "all"}:
        raise ValueError(f"unsupported PV operating state: {operating_state}")
    agg_spec = {
        "solar_power_w_obs": "median",
        irradiance_source: "mean",
        "Tamb_archive_C": "mean",
        "exclude_weather_fit": "max",
    }
    if "speed_kmh" in work.columns:
        agg_spec["speed_kmh"] = "median"
    work = work.set_index(pd.to_datetime(work["time_utc"], format="mixed", utc=True))
    work = (
        work.resample(f"{PV_FIT_RESAMPLE_SEC}s")
        .agg(agg_spec)
        .dropna()
        .reset_index()
    )
    work["exclude_weather_fit"] = work["exclude_weather_fit"].fillna(False).astype(bool)
    y_obs = smooth_series(work["solar_power_w_obs"], window=7)
    ghi = work[irradiance_source].to_numpy(dtype=float)
    tamb = work["Tamb_archive_C"].to_numpy(dtype=float)
    if operating_state == "all" or "speed_kmh" not in work.columns:
        state_mask = np.ones(len(work), dtype=bool)
        state_label = operating_state if "speed_kmh" in work.columns else f"{operating_state}_speed_unavailable"
    elif operating_state == "moving":
        state_mask = work["speed_kmh"].to_numpy(dtype=float) >= float(min_speed_kmh)
        state_label = operating_state
    else:
        state_mask = work["speed_kmh"].to_numpy(dtype=float) < float(min_speed_kmh)
        state_label = operating_state
    valid = (
        (~work["exclude_weather_fit"])
        & state_mask
        & np.isfinite(y_obs.to_numpy(dtype=float))
        & np.isfinite(ghi)
        & np.isfinite(tamb)
        & ((y_obs.to_numpy(dtype=float) > 20.0) | (ghi > 80.0))
    )
    if not np.any(valid):
        return PvFitResult(
            panel_gain=1.0,
            tcell_gain_c_per_wm2=0.03,
            objective=0.0,
            solar_rmse_w=float("nan"),
            irradiance_source=irradiance_source,
            operating_state=state_label,
            sample_count=0,
        )

    ghi_use = ghi[valid]
    tamb_use = tamb[valid]
    y_use = y_obs.to_numpy(dtype=float)[valid]

    def objective(x: np.ndarray) -> float:
        panel_gain, tcell_gain = [float(v) for v in x]
        tcell = tamb_use + tcell_gain * ghi_use
        base_pred = np.array([base_pv_power_unlimited(base_model, g, tc) for g, tc in zip(ghi_use, tcell)], dtype=float)
        pred = fitted_pv_power(base_model, base_pred, panel_gain)
        resid = y_use - pred
        delta = 120.0
        huber = np.where(np.abs(resid) <= delta, 0.5 * resid ** 2, delta * (np.abs(resid) - 0.5 * delta))
        return float(np.mean(huber))

    x0 = np.array([1.0, PV_TCELL_SEED_GAIN], dtype=float)
    # The cell-temperature interval brackets common NOCT-style coefficients;
    # values outside it usually indicate irradiance/tilt leakage, not physics.
    bounds = [(0.60, 1.25), (0.015, 0.05)]
    res = None
    try:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": PV_FIT_MAXITER})
    except Exception as exc:
        print(f"[pv-fit] optimizer failed ({type(exc).__name__}: {exc}); using the seed", flush=True)
    x, _ = finite_optimizer_candidate(res, x0)
    tcell = tamb_use + float(x[1]) * ghi_use
    base_pred = np.array([base_pv_power_unlimited(base_model, g, tc) for g, tc in zip(ghi_use, tcell)], dtype=float)
    pred = fitted_pv_power(base_model, base_pred, float(x[0]))
    rmse = float(np.sqrt(np.mean((y_use - pred) ** 2)))
    return PvFitResult(
        panel_gain=float(x[0]),
        tcell_gain_c_per_wm2=float(x[1]),
        objective=float(objective(x)),
        solar_rmse_w=rmse,
        irradiance_source=irradiance_source,
        operating_state=state_label,
        sample_count=int(np.sum(valid)),
    )


def stationary_panel_deployment_mask(
    frame: pd.DataFrame,
    *,
    stopped_speed_kmh: float = 2.0,
    minimum_dwell_sec: float = 300.0,
    maximum_sample_gap_sec: float = 60.0,
) -> np.ndarray:
    """Identify stops long enough for manual array deployment without using PV output."""
    if "speed_kmh" not in frame.columns:
        return np.zeros(len(frame), dtype=bool)
    if isinstance(frame.index, pd.DatetimeIndex):
        time_utc = pd.Series(frame.index, index=frame.index)
    elif "time_utc" in frame.columns:
        time_utc = pd.to_datetime(frame["time_utc"], format="mixed", utc=True, errors="coerce")
    else:
        return np.zeros(len(frame), dtype=bool)
    speed = pd.to_numeric(frame["speed_kmh"], errors="coerce")
    stopped = speed.lt(float(stopped_speed_kmh)) & time_utc.notna()
    gap_sec = time_utc.diff().dt.total_seconds()
    boundary = (
        stopped.ne(stopped.shift(fill_value=False))
        | gap_sec.isna()
        | gap_sec.gt(float(maximum_sample_gap_sec))
        | gap_sec.le(0.0)
    )
    group_id = boundary.cumsum()
    elapsed = time_utc.groupby(group_id).transform("max") - time_utc.groupby(group_id).transform("min")
    duration_sec = elapsed.dt.total_seconds().fillna(0.0)
    return (stopped & duration_sec.ge(float(minimum_dwell_sec))).to_numpy(dtype=bool)


def control_stop_mask(
    frame: pd.DataFrame,
    control_stop_km: List[float] | Tuple[float, ...] | np.ndarray | None,
    *,
    tolerance_km: float = 1.0,
) -> np.ndarray:
    """Identify declared control-stop rows from route distance, not PV output."""
    stops = np.asarray(list(control_stop_km or []), dtype=float)
    stops = stops[np.isfinite(stops)]
    if stops.size == 0 or "s_km" not in frame.columns:
        return np.zeros(len(frame), dtype=bool)
    distance = pd.to_numeric(frame["s_km"], errors="coerce").to_numpy(dtype=float)
    nearest = np.min(np.abs(distance[:, None] - stops[None, :]), axis=1)
    return np.isfinite(distance) & (nearest <= max(0.0, float(tolerance_km)))


def attach_archive_pv_model(
    log_df: pd.DataFrame,
    base_model: SolarCarModel,
    pv: PvFitResult,
    *,
    irradiance_source: str = "GHI_archive",
    stopped_speed_kmh: float = 2.0,
    deployment_min_dwell_sec: float = 300.0,
    deployment_max_sample_gap_sec: float = 60.0,
    horizontal_control_stop_km: List[float] | Tuple[float, ...] | np.ndarray | None = None,
    control_stop_tolerance_km: float = 1.0,
) -> pd.DataFrame:
    work = log_df.copy()
    if irradiance_source not in work.columns:
        raise ValueError(f"PV irradiance source is missing: {irradiance_source}")
    ghi = work[irradiance_source].to_numpy(dtype=float)
    tamb = work["Tamb_archive_C"].to_numpy(dtype=float)
    poa = np.array(ghi, copy=True)
    deployment_mask = np.zeros(len(work), dtype=bool)
    horizontal_control_mask = np.zeros(len(work), dtype=bool)
    tilt_fraction_by_row = np.zeros(len(work), dtype=float)
    if {
        "DNI_archive",
        "DHI_archive",
        "speed_kmh",
    }.issubset(work.columns) and irradiance_source == "GHI_archive":
        deployment_mask = stationary_panel_deployment_mask(
            work,
            stopped_speed_kmh=stopped_speed_kmh,
            minimum_dwell_sec=deployment_min_dwell_sec,
            maximum_sample_gap_sec=deployment_max_sample_gap_sec,
        )
        horizontal_control_mask = deployment_mask & control_stop_mask(
            work,
            horizontal_control_stop_km,
            tolerance_km=control_stop_tolerance_km,
        )
        tilt_fraction_by_row[deployment_mask] = float(np.clip(pv.stop_tilt_fraction, 0.0, 1.0))
        tilt_fraction_by_row[horizontal_control_mask] = 0.0
        poa_ideal = ideal_tracking_poa_wm2(
            ghi,
            pd.to_numeric(work["DNI_archive"], errors="coerce").fillna(0.0),
            pd.to_numeric(work["DHI_archive"], errors="coerce").fillna(0.0),
        )
        poa[deployment_mask] = (
            ghi[deployment_mask]
            + tilt_fraction_by_row[deployment_mask]
            * (poa_ideal[deployment_mask] - ghi[deployment_mask])
        )
    tcell = tamb + float(pv.tcell_gain_c_per_wm2) * poa
    base_pred = np.array(
        [base_pv_power_unlimited(base_model, g, tc) for g, tc in zip(poa, tcell)],
        dtype=float,
    )
    solar_unlimited = float(pv.panel_gain) * base_pred
    solar_model = fitted_pv_power(base_model, base_pred, float(pv.panel_gain))
    work["solar_power_w_archive_base"] = base_pred
    work["solar_power_w_unlimited_model"] = solar_unlimited
    work["solar_power_limit_loss_w_model"] = solar_unlimited - solar_model
    work["solar_power_w_external_weather_model"] = solar_model
    work["solar_power_w_model"] = solar_model
    work["POA_model"] = poa
    work["panel_deployed_model"] = deployment_mask
    work["panel_horizontal_control_stop_model"] = horizontal_control_mask
    work["panel_tilt_fraction_model"] = tilt_fraction_by_row
    work["solar_power_w_obs_smooth"] = smooth_series(work["solar_power_w_obs"].clip(lower=0.0), window=13)
    if "GHI_effective" in work.columns:
        denom = np.maximum(work["GHI_archive"].to_numpy(dtype=float), 1.0)
        work["solar_ratio"] = np.clip(work["GHI_effective"].to_numpy(dtype=float) / denom, 0.0, 1.8)
        work["GHI_pv_nowcast"] = work["GHI_effective"]
        if "Tcell_effective_C" in work.columns:
            work["Tcell_pv_nowcast_C"] = work["Tcell_effective_C"]
    else:
        work["solar_ratio"] = np.where(base_pred > 1.0, solar_model / base_pred, 1.0)
        work["GHI_effective"] = work["GHI_archive"]
        work["GHI_pv_nowcast"] = work["GHI_archive"]
        work["Tcell_pv_nowcast_C"] = tcell
    work["Tcell_model_C"] = tcell
    work["Tcell_effective_C"] = tcell
    work["pv_model_irradiance_source"] = irradiance_source
    return work


def fit_stop_tilt_fraction(
    log_df: pd.DataFrame,
    base_model: SolarCarModel,
    pv: PvFitResult,
    *,
    stopped_speed_kmh: float = 2.0,
    deployment_min_dwell_sec: float = 300.0,
    deployment_max_sample_gap_sec: float = 60.0,
    horizontal_control_stop_km: List[float] | Tuple[float, ...] | np.ndarray | None = None,
    control_stop_tolerance_km: float = 1.0,
) -> PvFitResult:
    """Fit only the bounded horizontal-to-ideal-POA interpolation at stops."""
    required = {"DNI_archive", "DHI_archive", "GHI_archive", "speed_kmh"}
    if not required.issubset(log_df.columns):
        return PvFitResult(**{**pv.__dict__, "stop_tilt_fraction": 0.0, "stop_sample_count": 0})
    stop_agg = {
        "solar_power_w_obs": "median",
        "GHI_archive": "mean",
        "DNI_archive": "mean",
        "DHI_archive": "mean",
        "Tamb_archive_C": "mean",
        "speed_kmh": "median",
        "exclude_weather_fit": "max",
    }
    if "s_km" in log_df.columns:
        stop_agg["s_km"] = "median"
    work = log_df.copy().set_index(pd.to_datetime(log_df["time_utc"], format="mixed", utc=True))
    work = (
        work.resample(f"{PV_FIT_RESAMPLE_SEC}s")
        .agg(stop_agg)
        .dropna()
    )
    deployed = stationary_panel_deployment_mask(
        work,
        stopped_speed_kmh=stopped_speed_kmh,
        minimum_dwell_sec=deployment_min_dwell_sec,
        maximum_sample_gap_sec=deployment_max_sample_gap_sec,
    )
    horizontal_control = deployed & control_stop_mask(
        work,
        horizontal_control_stop_km,
        tolerance_km=control_stop_tolerance_km,
    )
    valid = (
        (~work["exclude_weather_fit"].fillna(False).astype(bool))
        & deployed
        & (work["GHI_archive"] > 80.0)
        & (work["solar_power_w_obs"] > 20.0)
    )
    use = work.loc[valid]
    if len(use) < 10:
        return PvFitResult(**{**pv.__dict__, "stop_tilt_fraction": 0.0, "stop_sample_count": int(len(use))})
    ghi = use["GHI_archive"].to_numpy(dtype=float)
    dni = use["DNI_archive"].to_numpy(dtype=float)
    dhi = use["DHI_archive"].to_numpy(dtype=float)
    tamb = use["Tamb_archive_C"].to_numpy(dtype=float)
    observed = smooth_series(use["solar_power_w_obs"], window=5).to_numpy(dtype=float)
    poa_ideal = ideal_tracking_poa_wm2(ghi, dni, dhi)
    horizontal_control_use = horizontal_control[np.asarray(valid, dtype=bool)]

    def prediction(fraction: float) -> np.ndarray:
        fraction_by_row = np.where(horizontal_control_use, 0.0, float(fraction))
        poa = ghi + fraction_by_row * (poa_ideal - ghi)
        tcell = tamb + float(pv.tcell_gain_c_per_wm2) * poa
        base = np.array([base_pv_power_unlimited(base_model, g, tc) for g, tc in zip(poa, tcell)], dtype=float)
        return fitted_pv_power(base_model, base, float(pv.panel_gain))

    def objective(x: np.ndarray) -> float:
        residual = observed - prediction(float(x[0]))
        delta = 120.0
        loss = np.where(
            np.abs(residual) <= delta,
            0.5 * residual ** 2,
            delta * (np.abs(residual) - 0.5 * delta),
        )
        return float(np.mean(loss))

    seed = np.array([0.5], dtype=float)
    try:
        result = minimize(objective, seed, method="L-BFGS-B", bounds=[(0.0, 1.0)])
    except Exception:
        result = None
    candidate, _ = finite_optimizer_candidate(result, seed)
    fraction = float(np.clip(candidate[0], 0.0, 1.0))
    residual = observed - prediction(fraction)
    return PvFitResult(
        **{
            **pv.__dict__,
            "stop_tilt_fraction": fraction,
            "stop_solar_rmse_w": float(np.sqrt(np.mean(np.square(residual)))),
            "stop_sample_count": int(len(use)),
        }
    )


def build_ocv_curve(out_csv: Path) -> pd.DataFrame:
    ocv_df, _ = build_grounded_ocv_curve(out_csv)
    return ocv_df


def inverse_ocv_lookup(ocv_df: pd.DataFrame, voltage_v: float) -> float:
    work = ocv_df.sort_values("ocv_v")
    return float(np.interp(float(voltage_v), work["ocv_v"].to_numpy(), work["soc"].to_numpy()))


def rint_lookup(base_model: SolarCarModel, temp_c: float, soc: float) -> float:
    # SolarCarModel clamps lookup coordinates to the actual map axes.  Do not
    # duplicate those bounds here or make them look like resistance limits.
    return float(base_model.R_int(float(temp_c), float(soc)))


def has_identified_polarization_maps(base_model: SolarCarModel) -> bool:
    """Return true only for the independently identified dynamic map pair."""
    return bool(base_model.r1_map and base_model.tau_map)


def advance_polarization_voltage(
    base_model: SolarCarModel,
    polarization_v: float,
    current_a: float,
    dt_sec: float,
    temp_c: float,
    soc: float,
) -> float:
    """Advance V1 exactly for a zero-order-held current over one sample."""
    if not has_identified_polarization_maps(base_model):
        return 0.0
    tau_sec = float(base_model.polarization_tau(temp_c, soc))
    r1_ohm = float(base_model.R_polarization(temp_c, soc))
    alpha = math.exp(-max(0.0, float(dt_sec)) / max(tau_sec, 1.0e-9))
    return float(alpha * float(polarization_v) + (1.0 - alpha) * r1_ohm * float(current_a))


def battery_prior_penalty(soc0_seed: float, x: np.ndarray) -> float:
    soc0, e_nom_wh, rint_scale, r_line_ohm, eta_charge = [float(v) for v in x]
    prior = 0.0
    prior += 2.0 * ((soc0 - soc0_seed) / BATTERY_PRIOR_SOC0_SIGMA) ** 2
    prior += 6.0 * ((e_nom_wh - BATTERY_PRIOR_E_NOM_WH) / BATTERY_PRIOR_E_NOM_SIGMA_WH) ** 2
    prior += 1.5 * ((rint_scale - BATTERY_PRIOR_RINT_SCALE) / BATTERY_PRIOR_RINT_SIGMA) ** 2
    prior += 1.5 * ((r_line_ohm - BATTERY_PRIOR_RLINE_OHM) / BATTERY_PRIOR_RLINE_SIGMA_OHM) ** 2
    prior += 2.0 * ((eta_charge - BATTERY_PRIOR_ETA_CHARGE) / BATTERY_PRIOR_ETA_SIGMA) ** 2
    return float(prior)


def terminal_anchor_sigma(anchor: Dict[str, float] | None, key: str, default: float) -> float:
    """Return a positive evidence uncertainty without allowing overconfidence."""
    if not isinstance(anchor, dict):
        return float(default)
    try:
        value = float(anchor.get(key, default))
    except (TypeError, ValueError):
        value = float(default)
    return float(max(float(default), value))


def motion_prior_penalty(x: np.ndarray) -> float:
    cda, crr, p_aux_w, grade_scale, drive_eff_scale, headwind_gain = [float(v) for v in x]
    prior = 0.0
    prior += 400.0 * ((cda - MOTION_PRIOR_CDA) / MOTION_PRIOR_CDA_SIGMA) ** 2
    prior += 120.0 * ((crr - MOTION_PRIOR_CRR) / MOTION_PRIOR_CRR_SIGMA) ** 2
    prior += 200.0 * ((p_aux_w - MOTION_PRIOR_P_AUX_W) / MOTION_PRIOR_P_AUX_SIGMA_W) ** 2
    prior += 80.0 * ((grade_scale - MOTION_PRIOR_GRADE_SCALE) / MOTION_PRIOR_GRADE_SIGMA) ** 2
    prior += 180.0 * ((drive_eff_scale - MOTION_PRIOR_DRIVE_EFF_SCALE) / MOTION_PRIOR_DRIVE_EFF_SIGMA) ** 2
    prior += 260.0 * ((headwind_gain - MOTION_PRIOR_HEADWIND_GAIN) / MOTION_PRIOR_HEADWIND_SIGMA) ** 2
    return float(prior)


def clip_to_bounds_vec(x: np.ndarray, bounds: List[Tuple[float, float]]) -> np.ndarray:
    out = np.asarray(x, dtype=float).copy()
    for idx, (lo, hi) in enumerate(bounds):
        out[idx] = float(np.clip(out[idx], lo, hi))
    return out


def finite_optimizer_candidate(result, fallback: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Keep a finite optimizer iterate even when termination is iteration-limited."""
    base = np.asarray(fallback, dtype=float)
    if result is None:
        return base.copy(), False
    candidate = np.asarray(getattr(result, "x", np.asarray([])), dtype=float)
    if candidate.shape != base.shape or not np.all(np.isfinite(candidate)):
        return base.copy(), False
    return candidate.copy(), True


def clone_params(params: Params) -> Params:
    payload = {field.name: getattr(params, field.name) for field in fields(Params)}
    return Params(**payload)


def identity_shape_summary(name: str, x_grid: np.ndarray, y_grid: np.ndarray, *, reason: str = "identity") -> Dict[str, object]:
    return {
        "name": name,
        "sample_count": 0,
        "reason": reason,
        "global_log_gain": 0.0,
        "row_offsets": [0.0 for _ in x_grid],
        "col_offsets": [0.0 for _ in y_grid],
        "ratio_bounds": [1.0, 1.0],
        "rmse_before": float("nan"),
        "rmse_after": float("nan"),
        "correction_min": 1.0,
        "correction_max": 1.0,
    }


def unpack_shape_theta(theta: np.ndarray, nx: int, ny: int) -> Tuple[float, np.ndarray, np.ndarray]:
    theta = np.asarray(theta, dtype=float)
    g = float(theta[0])
    row = theta[1 : 1 + nx].astype(float).copy()
    col = theta[1 + nx : 1 + nx + ny].astype(float).copy()
    row -= float(np.mean(row))
    col -= float(np.mean(col))
    return g, row, col


def shape_log_surface_at(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    summary: Dict[str, object],
    x_samples: np.ndarray,
    y_samples: np.ndarray,
) -> np.ndarray:
    row = np.asarray(summary.get("row_offsets", []), dtype=float)
    col = np.asarray(summary.get("col_offsets", []), dtype=float)
    g = float(summary.get("global_log_gain", 0.0))
    row_interp = np.interp(np.asarray(x_samples, dtype=float), np.asarray(x_grid, dtype=float), row)
    col_interp = np.interp(np.asarray(y_samples, dtype=float), np.asarray(y_grid, dtype=float), col)
    return g + row_interp + col_interp


def fit_separable_shape_summary(
    name: str,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    x_samples: np.ndarray,
    y_samples: np.ndarray,
    base_values: np.ndarray,
    target_values: np.ndarray,
    ratio_bounds: Tuple[float, float],
    *,
    smooth_weight: float,
    anchor_weight: float,
) -> Dict[str, object]:
    x_grid = np.asarray(x_grid, dtype=float)
    y_grid = np.asarray(y_grid, dtype=float)
    x_samples = np.asarray(x_samples, dtype=float)
    y_samples = np.asarray(y_samples, dtype=float)
    base_values = np.asarray(base_values, dtype=float)
    target_values = np.asarray(target_values, dtype=float)
    valid = (
        np.isfinite(x_samples)
        & np.isfinite(y_samples)
        & np.isfinite(base_values)
        & np.isfinite(target_values)
        & (base_values > 1.0e-9)
        & (target_values > 1.0e-9)
    )
    if int(np.count_nonzero(valid)) < max(MAP_SHAPE_MIN_SAMPLES, len(x_grid) + len(y_grid)):
        return identity_shape_summary(name, x_grid, y_grid, reason="insufficient_samples")

    xs = x_samples[valid]
    ys = y_samples[valid]
    base = base_values[valid]
    target = target_values[valid]
    lo, hi = [float(v) for v in ratio_bounds]
    ratio = np.clip(target / np.maximum(base, 1.0e-9), lo, hi)
    log_target = np.log(np.maximum(ratio, 1.0e-9))
    nx = int(len(x_grid))
    ny = int(len(y_grid))

    def objective(theta: np.ndarray) -> float:
        g, row, col = unpack_shape_theta(theta, nx, ny)
        pred = g + np.interp(xs, x_grid, row) + np.interp(ys, y_grid, col)
        resid = log_target - pred
        delta = 0.08
        huber = np.where(np.abs(resid) <= delta, 0.5 * resid ** 2, delta * (np.abs(resid) - 0.5 * delta))
        smooth = smooth_weight * (
            np.mean(np.diff(row) ** 2) if nx >= 2 else 0.0
        ) + smooth_weight * (
            np.mean(np.diff(col) ** 2) if ny >= 2 else 0.0
        )
        anchor = anchor_weight * (np.mean(row ** 2) + np.mean(col ** 2)) + 0.25 * (g ** 2)
        return float(np.mean(huber) + smooth + anchor)

    x0 = np.zeros(1 + nx + ny, dtype=float)
    x0[0] = float(np.clip(np.median(log_target), -0.12, 0.12))
    bounds = [(-MAP_SHAPE_LOG_BOUND, MAP_SHAPE_LOG_BOUND)] * len(x0)
    res = None
    try:
        res = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": MAP_SHAPE_MAXITER},
        )
    except Exception as exc:
        print(f"[map-shape-fit] {name} failed ({type(exc).__name__}: {exc}); using zero correction", flush=True)
    theta, used_optimizer_iterate = finite_optimizer_candidate(res, x0)
    g, row, col = unpack_shape_theta(theta, nx, ny)
    summary = {
        "name": name,
        "sample_count": int(len(xs)),
        "reason": "fitted" if used_optimizer_iterate else "fallback_invalid_result",
        "optimizer_success": bool(res is not None and res.success),
        "optimizer_message": str(getattr(res, "message", "optimizer exception")),
        "global_log_gain": float(g),
        "row_offsets": [float(v) for v in row],
        "col_offsets": [float(v) for v in col],
        "ratio_bounds": [float(lo), float(hi)],
    }
    pred_log = shape_log_surface_at(x_grid, y_grid, summary, xs, ys)
    pred_scale = np.exp(pred_log)
    summary["rmse_before"] = float(np.sqrt(np.mean((target - base) ** 2)))
    summary["rmse_after"] = float(np.sqrt(np.mean((target - base * pred_scale) ** 2)))
    grid_scale = np.exp(float(g) + row[:, None] + col[None, :])
    summary["correction_min"] = float(np.min(grid_scale))
    summary["correction_max"] = float(np.max(grid_scale))
    return summary


def fit_separable_shape_with_holdout(
    name: str,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    x_samples: np.ndarray,
    y_samples: np.ndarray,
    base_values: np.ndarray,
    target_values: np.ndarray,
    group_values: np.ndarray,
    ratio_bounds: Tuple[float, float],
    *,
    smooth_weight: float,
    anchor_weight: float,
) -> Dict[str, object]:
    """Fit on earlier groups and adopt only when the last group improves.

    Race-log map warps are flexible enough to absorb weather, OCV, or timing
    error.  The final race day is therefore excluded from the optimizer and is
    used only as an adoption gate.  A failed gate returns an identity warp so a
    grounded product/test map remains active.
    """
    x_samples = np.asarray(x_samples, dtype=float)
    y_samples = np.asarray(y_samples, dtype=float)
    base_values = np.asarray(base_values, dtype=float)
    target_values = np.asarray(target_values, dtype=float)
    groups = np.asarray(group_values, dtype=object)
    if not (
        x_samples.shape
        == y_samples.shape
        == base_values.shape
        == target_values.shape
        == groups.shape
    ):
        raise ValueError(f"{name}: map-shape sample arrays must have equal shape")

    valid = (
        np.isfinite(x_samples)
        & np.isfinite(y_samples)
        & np.isfinite(base_values)
        & np.isfinite(target_values)
        & (base_values > 1.0e-9)
        & (target_values > 1.0e-9)
        & pd.notna(groups)
    )
    unique_groups = list(pd.Series(groups[valid]).dropna().drop_duplicates())
    try:
        unique_groups = sorted(unique_groups, key=float)
    except (TypeError, ValueError):
        unique_groups = sorted(unique_groups, key=lambda value: str(value))

    minimum = max(MAP_SHAPE_MIN_SAMPLES, len(x_grid) + len(y_grid))
    if len(unique_groups) < 2:
        rejected = identity_shape_summary(name, x_grid, y_grid, reason="no_independent_holdout")
        rejected.update(
            {
                "adopted": False,
                "adoption_reason": "at_least_two_independent_groups_are_required",
                "training_sample_count": 0,
                "validation_sample_count": 0,
            }
        )
        return rejected

    holdout_group = unique_groups[-1]
    holdout_mask = valid & (groups == holdout_group)
    training_mask = valid & ~holdout_mask
    training_count = int(np.count_nonzero(training_mask))
    validation_count = int(np.count_nonzero(holdout_mask))
    if training_count < minimum or validation_count < MAP_SHAPE_MIN_SAMPLES:
        rejected = identity_shape_summary(name, x_grid, y_grid, reason="insufficient_holdout_samples")
        rejected.update(
            {
                "adopted": False,
                "adoption_reason": "independent_holdout_sample_gate_failed",
                "holdout_group": holdout_group.item() if hasattr(holdout_group, "item") else holdout_group,
                "training_sample_count": training_count,
                "validation_sample_count": validation_count,
            }
        )
        return rejected

    candidate = fit_separable_shape_summary(
        name,
        x_grid,
        y_grid,
        x_samples[training_mask],
        y_samples[training_mask],
        base_values[training_mask],
        target_values[training_mask],
        ratio_bounds,
        smooth_weight=smooth_weight,
        anchor_weight=anchor_weight,
    )
    holdout_target = target_values[holdout_mask]
    holdout_base = base_values[holdout_mask]
    holdout_scale = np.exp(
        shape_log_surface_at(
            np.asarray(x_grid, dtype=float),
            np.asarray(y_grid, dtype=float),
            candidate,
            x_samples[holdout_mask],
            y_samples[holdout_mask],
        )
    )
    rmse_before = float(np.sqrt(np.mean(np.square(holdout_target - holdout_base))))
    rmse_after = float(np.sqrt(np.mean(np.square(holdout_target - holdout_base * holdout_scale))))
    ratio = rmse_after / max(rmse_before, 1.0e-12)
    fitted = str(candidate.get("reason", "")) == "fitted"
    training_improved = float(candidate.get("rmse_after", math.inf)) <= float(
        candidate.get("rmse_before", -math.inf)
    )
    adopted = bool(
        fitted
        and training_improved
        and np.isfinite(ratio)
        and ratio <= MAP_SHAPE_HOLDOUT_RMSE_RATIO_MAX
    )
    audit = {
        "adopted": adopted,
        "adoption_reason": (
            "training_and_last_group_holdout_improved"
            if adopted
            else "last_group_holdout_did_not_improve"
        ),
        "holdout_group": holdout_group.item() if hasattr(holdout_group, "item") else holdout_group,
        "training_sample_count": training_count,
        "validation_sample_count": validation_count,
        "validation_rmse_before": rmse_before,
        "validation_rmse_after": rmse_after,
        "validation_rmse_ratio": ratio,
        "validation_rmse_ratio_max": MAP_SHAPE_HOLDOUT_RMSE_RATIO_MAX,
    }
    if adopted:
        candidate.update(audit)
        return candidate

    rejected = identity_shape_summary(name, x_grid, y_grid, reason="holdout_gate_rejected")
    rejected.update(audit)
    rejected["candidate_fit"] = {
        "reason": candidate.get("reason", ""),
        "rmse_before": candidate.get("rmse_before"),
        "rmse_after": candidate.get("rmse_after"),
        "correction_min": candidate.get("correction_min"),
        "correction_max": candidate.get("correction_max"),
    }
    return rejected


def independent_map_shape_groups(frame: pd.DataFrame) -> np.ndarray:
    """Return race-day/date labels without using any target measurement."""
    if "day" in frame.columns:
        day = pd.to_numeric(frame["day"], errors="coerce")
        if day.notna().any():
            return day.to_numpy(dtype=object)
    if "time_utc" in frame.columns:
        time_utc = pd.to_datetime(frame["time_utc"], format="mixed", utc=True, errors="coerce")
        return time_utc.dt.tz_convert(TIMEZONE_LOCAL).dt.date.astype(object).to_numpy()
    return np.full(len(frame), np.nan, dtype=object)


def apply_shape_summary_to_df(
    df: pd.DataFrame,
    summary: Dict[str, object],
    *,
    lower: float,
    upper: float,
) -> pd.DataFrame:
    x_grid = df.index.to_numpy(dtype=float)
    y_grid = df.columns.to_numpy(dtype=float)
    row = np.asarray(summary.get("row_offsets", []), dtype=float)
    col = np.asarray(summary.get("col_offsets", []), dtype=float)
    if len(row) != len(x_grid) or len(col) != len(y_grid):
        return df.copy()
    corr = np.exp(float(summary.get("global_log_gain", 0.0)) + row[:, None] + col[None, :])
    out = df.astype(float) * corr
    return out.clip(lower=lower, upper=upper)


def scaled_shape_summary(summary: Dict[str, object], share: float, name: str) -> Dict[str, object]:
    share = float(np.clip(share, 0.0, 1.0))
    out = dict(summary)
    out["name"] = name
    out["share_of_combined_log_correction"] = share
    out["global_log_gain"] = float(summary.get("global_log_gain", 0.0)) * share
    out["row_offsets"] = [float(v) * share for v in summary.get("row_offsets", [])]
    out["col_offsets"] = [float(v) * share for v in summary.get("col_offsets", [])]
    out["reason"] = f"shared_from_{summary.get('name', 'combined')}"
    return out


def fit_ocv_offset_summary(
    replay_df: pd.DataFrame,
    ocv_df: pd.DataFrame,
) -> Dict[str, object]:
    """Fit a smooth, endpoint-anchored OCV correction from low-current samples."""
    required = {
        "soc_pred",
        "battery_current_a_obs",
        "battery_voltage_v_obs",
        "battery_voltage_v_pred",
        "exclude_voltage_fit",
    }
    if not required.issubset(replay_df.columns):
        return {"name": "ocv_soc_map", "reason": "missing_columns", "sample_count": 0}

    valid = (
        (~replay_df["exclude_voltage_fit"].fillna(False).astype(bool))
        & np.isfinite(replay_df["soc_pred"])
        & np.isfinite(replay_df["battery_current_a_obs"])
        & np.isfinite(replay_df["battery_voltage_v_obs"])
        & np.isfinite(replay_df["battery_voltage_v_pred"])
        & (replay_df["battery_voltage_v_obs"] >= INVALID_PACK_VOLTAGE_MIN_V)
        & (replay_df["battery_current_a_obs"].abs() <= REST_SOC_CURRENT_MAX_A)
    )
    work = replay_df.loc[valid].copy()
    if len(work) < 200:
        return {"name": "ocv_soc_map", "reason": "insufficient_samples", "sample_count": int(len(work))}

    soc = work["soc_pred"].to_numpy(dtype=float)
    residual = (
        work["battery_voltage_v_obs"].to_numpy(dtype=float)
        - work["battery_voltage_v_pred"].to_numpy(dtype=float)
    )
    knots = np.linspace(0.0, 1.0, 21)

    # Equalize SoC-bin influence so long stationary intervals do not dominate.
    bin_index = np.clip(np.digitize(soc, knots) - 1, 0, len(knots) - 2)
    counts = np.bincount(bin_index, minlength=len(knots) - 1).astype(float)
    weights = 1.0 / np.maximum(counts[bin_index], 1.0)
    weights /= max(float(np.mean(weights)), 1.0e-12)

    x0 = np.zeros(len(knots), dtype=float)
    for idx in range(1, len(knots) - 1):
        near = np.abs(soc - knots[idx]) <= 0.04
        if np.any(near):
            x0[idx] = float(np.clip(np.nanmedian(residual[near]), -1.5, 1.5))
    x0[1:-1] = smooth_series(pd.Series(x0[1:-1]), window=5).to_numpy(dtype=float)
    x0[0] = 0.0
    x0[-1] = 0.0

    def objective(offsets: np.ndarray) -> float:
        correction = np.interp(soc, knots, np.asarray(offsets, dtype=float))
        error = residual - correction
        delta = 0.35
        huber = np.where(
            np.abs(error) <= delta,
            0.5 * error ** 2,
            delta * (np.abs(error) - 0.5 * delta),
        )
        curvature = np.diff(np.asarray(offsets, dtype=float), n=2)
        smooth_penalty = 1.8 * float(np.mean(curvature ** 2)) if len(curvature) else 0.0
        magnitude_penalty = 0.04 * float(np.mean(np.asarray(offsets, dtype=float)[1:-1] ** 2))
        return float(np.average(huber, weights=weights) + smooth_penalty + magnitude_penalty)

    bounds = [(0.0, 0.0)] + [(-2.0, 2.0)] * (len(knots) - 2) + [(0.0, 0.0)]
    res = None
    try:
        res = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": MAP_SHAPE_MAXITER},
        )
    except Exception as exc:
        print(f"[map-shape-fit] ocv_soc_map failed ({type(exc).__name__}: {exc}); using zero correction", flush=True)
    offsets, used_optimizer_iterate = finite_optimizer_candidate(res, x0)
    offsets = np.asarray(offsets, dtype=float)
    before_rmse = float(np.sqrt(np.average(residual ** 2, weights=weights)))
    after_residual = residual - np.interp(soc, knots, offsets)
    after_rmse = float(np.sqrt(np.average(after_residual ** 2, weights=weights)))
    return {
        "name": "ocv_soc_map",
        "reason": "fitted" if used_optimizer_iterate else "fallback_invalid_result",
        "sample_count": int(len(work)),
        "optimizer_success": bool(res is not None and res.success),
        "optimizer_message": str(getattr(res, "message", "optimizer exception")),
        "soc_knots": [float(value) for value in knots],
        "voltage_offsets_v": [float(value) for value in offsets],
        "endpoint_offsets_fixed_v": [0.0, 0.0],
        "weighted_rmse_before_v": before_rmse,
        "weighted_rmse_after_v": after_rmse,
        "correction_min_v": float(np.min(offsets)),
        "correction_max_v": float(np.max(offsets)),
        "evidence": "valid low-current race-log voltage residuals with equal SoC-bin weighting",
    }


def apply_ocv_offset_summary(ocv_df: pd.DataFrame, summary: Dict[str, object]) -> pd.DataFrame:
    out = ocv_df.copy()
    knots = np.asarray(summary.get("soc_knots", []), dtype=float)
    offsets = np.asarray(summary.get("voltage_offsets_v", []), dtype=float)
    if len(knots) < 2 or len(knots) != len(offsets):
        return out
    soc = pd.to_numeric(out["soc"], errors="coerce").to_numpy(dtype=float)
    base = pd.to_numeric(out["ocv_v"], errors="coerce").to_numpy(dtype=float)
    corrected_raw = base + np.interp(soc, knots, offsets)
    corrected = np.maximum.accumulate(corrected_raw)
    out["ocv_v"] = corrected
    summary["monotonic_projection_max_adjustment_v"] = float(
        np.max(np.abs(corrected - corrected_raw))
    )
    return out


def build_model_from_map_assets(base_model: SolarCarModel, map_assets: Dict[str, Path]) -> SolarCarModel:
    params = clone_params(base_model.p)
    if "r1_map" in map_assets and "tau_map" in map_assets:
        params.rint_includes_series_path = True
        params.rint_scale = 1.0
        params.r_line_ohm = 0.0
    return SolarCarModel(
        os.fspath(map_assets["drive_eff_map"]),
        os.fspath(map_assets["regen_eff_map"]),
        os.fspath(map_assets["rint_map"]),
        params=params,
        panel_eff_map_path=os.fspath(map_assets["panel_eff_map"]),
        mppt_eff_map_path=os.fspath(map_assets["mppt_eff_map"]),
        drive_map_eco_path=os.fspath(map_assets["drive_map_eco"]),
        drive_map_power_path=os.fspath(map_assets["drive_map_power"]),
        regen_map_eco_path=os.fspath(map_assets["regen_map_eco"]),
        regen_map_power_path=os.fspath(map_assets["regen_map_power"]),
        ocv_soc_map_path=os.fspath(map_assets.get("ocv_soc_map", "")),
        r1_map_path=os.fspath(map_assets.get("r1_map", "")),
        tau_map_path=os.fspath(map_assets.get("tau_map", "")),
    )


def infer_soc_from_loaded_state(
    voltage_v: float,
    current_a: float,
    temp_c: float,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    *,
    rint_scale: float = 1.0,
    r_line_ohm: float | None = None,
) -> float:
    if not (np.isfinite(voltage_v) and np.isfinite(current_a) and np.isfinite(temp_c)):
        return float("nan")
    z = float(np.clip(inverse_ocv_lookup(ocv_df, float(voltage_v)), 0.0, 1.0))
    r_line = float(base_model.p.r_line_ohm if r_line_ohm is None else r_line_ohm)
    for _ in range(16):
        r_total = max(1.0e-5, float(rint_scale) * rint_lookup(base_model, temp_c, z) + r_line)
        ocv_v = float(voltage_v) + float(current_a) * r_total
        z_next = float(np.clip(inverse_ocv_lookup(ocv_df, ocv_v), 0.0, 1.0))
        if abs(z_next - z) < 1.0e-6:
            break
        z = z_next
    return z


def build_retire_anchor(log_df: pd.DataFrame, ocv_df: pd.DataFrame, base_model: SolarCarModel) -> Dict[str, float]:
    valid = (
        np.isfinite(log_df["battery_voltage_v"])
        & np.isfinite(log_df["battery_current_a"])
        & np.isfinite(log_df["Tamb_archive_C"])
        & np.isfinite(log_df["s_km"])
        & (log_df["battery_voltage_v"] >= INVALID_PACK_VOLTAGE_MIN_V)
    )
    window = log_df.loc[valid & (log_df["s_km"] >= ACTUAL_RACE_END_KM - 1.0)].copy()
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
    window["soc_target"] = soc_targets
    return {
        "count": int(len(window)),
        "s_km": float(window["s_km"].median()),
        "time_utc": iso_z(pd.to_datetime(window["time_utc"].iloc[-1], utc=True).to_pydatetime()),
        "voltage_v": float(window["battery_voltage_v"].median()),
        "current_a": float(window["battery_current_a"].median()),
        "temp_c": float(window["Tamb_archive_C"].median()),
        "soc_target": float(np.nanmedian(window["soc_target"].to_numpy(dtype=float))),
    }


def terminal_anchor_window(df: pd.DataFrame, s_center_km: float) -> np.ndarray:
    s_vals = df["s_km"].to_numpy(dtype=float)
    finite = np.isfinite(s_vals)
    if not finite.any():
        return np.zeros(len(df), dtype=bool)
    mask = finite & (np.abs(s_vals - float(s_center_km)) <= 1.5)
    if "exclude_voltage_fit" in df.columns:
        mask &= ~df["exclude_voltage_fit"].fillna(False).to_numpy(dtype=bool)
    if "battery_voltage_v" in df.columns:
        voltage = pd.to_numeric(df["battery_voltage_v"], errors="coerce").to_numpy(dtype=float)
        mask &= np.isfinite(voltage) & (voltage >= INVALID_PACK_VOLTAGE_MIN_V)
    if not np.any(mask):
        idx = int(np.nanargmin(np.abs(np.where(finite, s_vals, np.nan) - float(s_center_km))))
        mask = np.zeros(len(df), dtype=bool)
        mask[idx] = True
    else:
        terminal_indices = np.flatnonzero(mask)[-6:]
        mask = np.zeros(len(df), dtype=bool)
        mask[terminal_indices] = True
    return mask


def build_stage_anchors(
    df: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    *,
    min_dwell_sec: float = STAGE_ANCHOR_MIN_DWELL_SEC,
    speed_max_kmh: float = REST_SOC_SPEED_MAX_KMH,
    current_max_a: float = REST_SOC_CURRENT_MAX_A,
) -> List[Dict[str, float]]:
    work = df.copy()
    if work.empty:
        return []
    time_utc = pd.to_datetime(work["time_utc"], format="mixed", utc=True, errors="coerce")
    valid = (
        np.isfinite(work["battery_voltage_v"])
        & np.isfinite(work["battery_current_a"])
        & np.isfinite(work["Tamb_archive_C"])
        & (work["battery_voltage_v"] >= REST_SOC_VOLTAGE_MIN_V)
        & (pd.to_numeric(work["speed_kmh"], errors="coerce").fillna(0.0) <= float(speed_max_kmh))
        & (pd.to_numeric(work["battery_current_a"], errors="coerce").abs() <= float(current_max_a))
        & time_utc.notna()
    )
    if not bool(valid.any()):
        return []

    dt_sec = pd.to_numeric(work.get("dt_sec"), errors="coerce").fillna(5.0).clip(lower=0.0).to_numpy(dtype=float)
    stationary_idx = np.flatnonzero(valid.to_numpy(dtype=bool))
    if stationary_idx.size == 0:
        return []

    anchors: List[Dict[str, float]] = []
    groups: List[np.ndarray] = []
    start = 0
    for pos in range(1, len(stationary_idx) + 1):
        split = pos == len(stationary_idx)
        if not split:
            cur = int(stationary_idx[pos])
            prev = int(stationary_idx[pos - 1])
            split = (cur - prev) > 1
        if split:
            groups.append(stationary_idx[start:pos])
            start = pos

    for group in groups:
        dwell_sec = float(np.sum(dt_sec[group]))
        if dwell_sec < float(min_dwell_sec):
            continue
        window = work.iloc[group].copy()
        soc_target = infer_soc_from_loaded_state(
            float(window["battery_voltage_v"].median()),
            float(window["battery_current_a"].median()),
            float(window["Tamb_archive_C"].median()),
            ocv_df,
            base_model,
        )
        anchor = {
            "time_utc": pd.to_datetime(window["time_utc"].iloc[len(window) // 2], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "s_km": float(window["s_km"].median()),
            "voltage_v": float(window["battery_voltage_v"].median()),
            "current_a": float(window["battery_current_a"].median()),
            "temp_c": float(window["Tamb_archive_C"].median()),
            "soc_target": float(soc_target),
            "dwell_sec": dwell_sec,
        }
        anchors.append(anchor)
    return anchors


def stage_anchor_windows(
    df: pd.DataFrame,
    stage_anchors: List[Dict[str, float]] | None,
    *,
    window_sec: float = STAGE_ANCHOR_WINDOW_SEC,
) -> List[np.ndarray]:
    if not stage_anchors:
        return []
    time_utc = pd.to_datetime(df["time_utc"], format="mixed", utc=True, errors="coerce")
    masks: List[np.ndarray] = []
    for anchor in stage_anchors:
        raw = str(anchor.get("time_utc", "") or "").strip()
        if not raw:
            continue
        try:
            anchor_time = pd.Timestamp(raw, tz="UTC")
        except Exception:
            try:
                anchor_time = pd.to_datetime(raw, utc=True)
            except Exception:
                continue
        delta_sec = (time_utc - anchor_time).dt.total_seconds().abs()
        mask = (delta_sec <= float(window_sec)).fillna(False).to_numpy(dtype=bool)
        if not np.any(mask):
            valid_idx = np.flatnonzero(time_utc.notna().to_numpy(dtype=bool))
            if valid_idx.size == 0:
                continue
            nearest = valid_idx[int(np.argmin(delta_sec.iloc[valid_idx].to_numpy(dtype=float)))]
            mask = np.zeros(len(df), dtype=bool)
            mask[int(nearest)] = True
        masks.append(mask)
    return masks


def replay_segment_start_mask(
    df: pd.DataFrame,
    *,
    gap_hours: float = 2.0,
    backtrack_km: float = 1.0,
) -> np.ndarray:
    n = len(df)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    mask[0] = True
    if n == 1:
        return mask

    if "day" in df.columns:
        day_vals = pd.to_numeric(df["day"], errors="coerce").to_numpy(dtype=float)
        day_jump = (
            np.isfinite(day_vals[1:])
            & np.isfinite(day_vals[:-1])
            & (day_vals[1:] != day_vals[:-1])
        )
        mask[1:] |= day_jump

    if "time_utc" in df.columns:
        t_utc = pd.to_datetime(df["time_utc"], format="mixed", utc=True, errors="coerce")
        gap_h = t_utc.diff().dt.total_seconds().to_numpy(dtype=float) / 3600.0
        mask[1:] |= np.isfinite(gap_h[1:]) & (gap_h[1:] > float(gap_hours))

    if "s_km" in df.columns:
        s_vals = pd.to_numeric(df["s_km"], errors="coerce").to_numpy(dtype=float)
        ds = s_vals[1:] - s_vals[:-1]
        mask[1:] |= np.isfinite(ds) & (ds < -float(backtrack_km))
    return mask


def segment_anchor_soc_from_observation(
    row,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    rint_scale: float,
    r_line_ohm: float,
    default_soc: float,
) -> float:
    voltage_v = float(getattr(row, "battery_voltage_v", float("nan")))
    current_a = float(getattr(row, "battery_current_a", float("nan")))
    temp_c = float(getattr(row, "Tamb_archive_C", 25.0))
    if np.isfinite(voltage_v) and np.isfinite(current_a) and np.isfinite(temp_c) and voltage_v >= INVALID_PACK_VOLTAGE_MIN_V:
        z_obs = infer_soc_from_loaded_state(
            voltage_v,
            current_a,
            temp_c,
            ocv_df,
            base_model,
            rint_scale=float(rint_scale),
            r_line_ohm=float(r_line_ohm),
        )
        if np.isfinite(z_obs):
            return float(np.clip(z_obs, 0.02, 1.0))
    return float(np.clip(default_soc, 0.02, 1.0))


def robust_segment_anchor_soc(
    df: pd.DataFrame,
    start_idx: int,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    rint_scale: float,
    r_line_ohm: float,
    default_soc: float,
    *,
    lookahead_rows: int = 120,
) -> float:
    """Estimate a restart SoC from a short, stationary, valid-voltage window.

    Race log files occasionally begin with one stale row or zero-valued voltage.
    Using that single row can carry the previous day's integrated SoC into the next
    day and create an artificial full battery.  A robust median over the first
    valid low-speed samples preserves the measured overnight state instead.
    """
    stop = min(len(df), int(start_idx) + max(1, int(lookahead_rows)))
    window = df.iloc[int(start_idx) : stop].copy()
    if window.empty:
        return float(np.clip(default_soc, base_model.p.soc_min, base_model.p.soc_max))

    voltage = pd.to_numeric(window.get("battery_voltage_v"), errors="coerce")
    current = pd.to_numeric(window.get("battery_current_a"), errors="coerce")
    temp = pd.to_numeric(window.get("Tamb_archive_C"), errors="coerce")
    speed = pd.to_numeric(window.get("speed_kmh"), errors="coerce")
    valid = (
        voltage.notna()
        & current.notna()
        & temp.notna()
        & (voltage >= INVALID_PACK_VOLTAGE_MIN_V)
    )
    stable = valid & speed.notna() & (speed <= REST_SOC_SPEED_MAX_KMH) & (current.abs() <= REST_SOC_CURRENT_MAX_A)
    selected = window.loc[stable] if int(stable.sum()) >= 3 else window.loc[valid].head(12)
    if selected.empty:
        return float(np.clip(default_soc, base_model.p.soc_min, base_model.p.soc_max))

    estimates = [
        infer_soc_from_loaded_state(
            float(row.battery_voltage_v),
            float(row.battery_current_a),
            float(row.Tamb_archive_C),
            ocv_df,
            base_model,
            rint_scale=float(rint_scale),
            r_line_ohm=float(r_line_ohm),
        )
        for row in selected.itertuples(index=False)
    ]
    finite = np.asarray([value for value in estimates if np.isfinite(value)], dtype=float)
    if finite.size == 0:
        return float(np.clip(default_soc, base_model.p.soc_min, base_model.p.soc_max))
    return float(np.clip(np.nanmedian(finite), base_model.p.soc_min, base_model.p.soc_max))


def rest_soc_targets(df: pd.DataFrame, ocv_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    mask = (
        (~df["exclude_voltage_fit"])
        & np.isfinite(df["battery_voltage_v"])
        & np.isfinite(df["battery_current_a"])
        & np.isfinite(df["speed_kmh"])
        & (df["battery_voltage_v"] >= REST_SOC_VOLTAGE_MIN_V)
        & (df["speed_kmh"] <= REST_SOC_SPEED_MAX_KMH)
        & (df["battery_current_a"].abs() <= REST_SOC_CURRENT_MAX_A)
    )
    soc_obs = np.full(len(df), np.nan, dtype=float)
    if mask.any():
        work = ocv_df.sort_values("ocv_v")
        soc_obs[mask.to_numpy(dtype=bool)] = np.interp(
            df.loc[mask, "battery_voltage_v"].to_numpy(dtype=float),
            work["ocv_v"].to_numpy(dtype=float),
            work["soc"].to_numpy(dtype=float),
        )
    return mask.to_numpy(dtype=bool), soc_obs


def make_battery_starts(soc0_seed: float, soc0_hi: float) -> List[np.ndarray]:
    starts = [
        np.array([soc0_seed, BATTERY_PRIOR_E_NOM_WH, 0.93, 0.010, 0.990], dtype=float),
        np.array([min(soc0_hi, soc0_seed + 0.01), BATTERY_PRIOR_E_NOM_WH, 0.96, 0.006, 0.980], dtype=float),
        np.array([min(soc0_hi, soc0_seed + 0.02), 2960.0, 0.90, 0.012, 0.995], dtype=float),
        np.array([max(0.88, soc0_seed - 0.01), 3010.0, 0.95, 0.005, 0.985], dtype=float),
        np.array([min(soc0_hi, soc0_seed + 0.03), 2900.0, 0.91, 0.011, 0.975], dtype=float),
        np.array([max(0.86, soc0_seed - 0.02), 3011.0, 0.94, 0.008, 0.998], dtype=float),
        np.array([max(0.84, soc0_seed - 0.03), 2985.0, 0.92, 0.009, 0.972], dtype=float),
        np.array([min(soc0_hi, soc0_seed + 0.04), 2930.0, 0.955, 0.007, 0.992], dtype=float),
    ]
    return starts


def make_motion_starts(x0: np.ndarray) -> List[np.ndarray]:
    starts = [
        x0,
        np.array([0.100, 0.0080, 24.0, 0.90, 1.00, 0.10], dtype=float),
        np.array([0.120, 0.0055, 18.0, 1.05, 1.04, 0.15], dtype=float),
        np.array([0.110, 0.0070, 21.0, 1.00, 1.02, 0.12], dtype=float),
        np.array([0.105, 0.0090, 21.5, 0.82, 0.97, 0.08], dtype=float),
        np.array([0.115, 0.0060, 20.5, 0.94, 0.94, 0.18], dtype=float),
        np.array([0.108, 0.0105, 25.0, 0.76, 0.92, 0.05], dtype=float),
        np.array([0.112, 0.0045, 17.0, 1.08, 1.08, 0.22], dtype=float),
        np.array([0.103, 0.0065, 21.2, 0.88, 0.95, 0.03], dtype=float),
        np.array([0.118, 0.0085, 22.0, 0.70, 1.10, 0.25], dtype=float),
    ]
    return starts


def battery_replay_voltage(
    df: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    soc0: float,
    e_nom_wh: float,
    rint_scale: float,
    r_line_ohm: float,
    eta_charge: float,
) -> Tuple[np.ndarray, np.ndarray]:
    soc_vals = []
    v_preds = []
    z = float(np.clip(soc0, base_model.p.soc_min, base_model.p.soc_max))
    segment_starts = replay_segment_start_mask(df)
    polarization_v = 0.0
    for idx, row in enumerate(df.itertuples(index=False)):
        if idx > 0 and segment_starts[idx]:
            # A segment boundary denotes a sufficiently long or discontinuous
            # gap; an unobserved V1 state must not leak across that boundary.
            polarization_v = 0.0
            z = robust_segment_anchor_soc(
                df,
                idx,
                ocv_df,
                base_model,
                float(rint_scale),
                float(r_line_ohm),
                z,
            )
        soc_vals.append(z)
        ocv_v = float(np.interp(z, ocv_df["soc"].to_numpy(), ocv_df["ocv_v"].to_numpy()))
        temp_c = float(getattr(row, "Tamb_archive_C", 25.0))
        r_ohm = max(1.0e-5, rint_scale * rint_lookup(base_model, temp_c, z) + r_line_ohm)
        i_obs = float(getattr(row, "battery_current_a"))
        v_preds.append(ocv_v - i_obs * r_ohm - polarization_v)
        dt_sec = float(getattr(row, "dt_sec"))
        polarization_v = advance_polarization_voltage(
            base_model,
            polarization_v,
            i_obs,
            dt_sec,
            temp_c,
            z,
        )
        z = battery_soc_step(z, i_obs, dt_sec, e_nom_wh, eta_charge)
        z = float(np.clip(z, base_model.p.soc_min, base_model.p.soc_max))
    return np.asarray(soc_vals, dtype=float), np.asarray(v_preds, dtype=float)


def battery_soc_step(
    soc: float,
    current_a: float,
    dt_sec: float,
    e_nom_wh: float,
    eta_charge: float,
) -> float:
    """Advance charge SoC by coulomb counting using the documented pack capacity.

    The former P/E update changes its effective Ah capacity with terminal voltage.
    SoC is a charge state, so the identification replay must integrate current.
    ``e_nom_wh`` remains fitted and is converted to Ah using the pack nominal
    voltage implied by the 3011 Wh, 5.5 Ah/cell, 6-parallel product configuration.
    """
    q_nom_ah = max(float(e_nom_wh) / BATTERY_NOMINAL_VOLTAGE_V, 1.0)
    current = float(current_a)
    coulombic_efficiency = float(eta_charge) if current < 0.0 else 1.0
    return float(soc) - coulombic_efficiency * current * float(dt_sec) / (3600.0 * q_nom_ah)


def dcir_observations(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate pack DC resistance from local voltage/current steps."""
    current = pd.to_numeric(df["battery_current_a"], errors="coerce").to_numpy(dtype=float)
    voltage = pd.to_numeric(df["battery_voltage_v"], errors="coerce").to_numpy(dtype=float)
    dt_sec = pd.to_numeric(df["dt_sec"], errors="coerce").to_numpy(dtype=float)
    delta_i = np.diff(current, prepend=np.nan)
    delta_v = np.diff(voltage, prepend=np.nan)
    segment_starts = replay_segment_start_mask(df)
    valid = (
        (~segment_starts)
        & np.isfinite(delta_i)
        & np.isfinite(delta_v)
        & np.isfinite(dt_sec)
        & (dt_sec > 0.0)
        & (dt_sec <= 10.0)
        & (np.abs(delta_i) >= BATTERY_DCIR_DELTA_I_MIN_A)
        & (np.abs(delta_i) <= BATTERY_DCIR_DELTA_I_MAX_A)
        & np.isfinite(voltage)
        & (voltage >= INVALID_PACK_VOLTAGE_MIN_V)
    )
    if "exclude_voltage_fit" in df.columns:
        excluded = df["exclude_voltage_fit"].fillna(False).to_numpy(dtype=bool)
        valid &= ~excluded & ~np.roll(excluded, 1)
    resistance = np.full(len(df), np.nan, dtype=float)
    resistance[valid] = -delta_v[valid] / delta_i[valid]
    valid &= (
        np.isfinite(resistance)
        & (resistance >= BATTERY_DCIR_MIN_OHM)
        & (resistance <= BATTERY_DCIR_MAX_OHM)
    )
    indices = np.flatnonzero(valid)
    return indices, resistance[indices]


def dcir_log_likelihood_penalty(
    df: pd.DataFrame,
    soc_values: np.ndarray,
    base_model: SolarCarModel,
    rint_scale: float,
    r_line_ohm: float,
    indices: np.ndarray,
    observed_ohm: np.ndarray,
) -> float:
    if len(indices) == 0:
        return 0.0
    temps = pd.to_numeric(df["Tamb_archive_C"], errors="coerce").to_numpy(dtype=float)
    predicted = np.asarray(
        [
            max(
                1.0e-5,
                float(rint_scale) * rint_lookup(base_model, temps[idx], soc_values[idx])
                + float(r_line_ohm),
            )
            for idx in indices
        ],
        dtype=float,
    )
    standardized = np.log(predicted / np.maximum(observed_ohm, 1.0e-5)) / BATTERY_DCIR_LOG_SIGMA
    abs_standardized = np.abs(standardized)
    huber = np.where(
        abs_standardized <= 2.0,
        0.5 * standardized ** 2,
        2.0 * (abs_standardized - 1.0),
    )
    return BATTERY_DCIR_OBJECTIVE_WEIGHT * float(np.mean(huber))


def fit_battery_parameters(
    fit_df: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    *,
    terminal_anchor: Dict[str, float] | None = None,
    stage_anchors: List[Dict[str, float]] | None = None,
    stage_anchor_weight: float = 8.0,
    restart_count: int = BATTERY_RESTART_COUNT,
    maxiter: int = BATTERY_FIT_MAXITER,
    fit_stride: int = 1,
) -> BatteryFitResult:
    use_df = fit_df.iloc[:: max(1, int(fit_stride))].reset_index(drop=True)
    valid = (
        (~use_df["exclude_voltage_fit"])
        & np.isfinite(use_df["battery_voltage_v"])
        & np.isfinite(use_df["battery_current_a"])
        & (use_df["battery_voltage_v"] >= INVALID_PACK_VOLTAGE_MIN_V)
    )
    if not valid.any():
        return BatteryFitResult(
            soc0=0.95,
            e_nom_wh=float(base_model.p.E_nom_Wh),
            rint_scale=1.0,
            r_line_ohm=0.01,
            eta_charge=0.985,
            objective=float("nan"),
            voltage_rmse_v=float("nan"),
        )

    v_start = float(use_df.loc[valid, "battery_voltage_v"].iloc[0])
    soc0_hi = soc_fit_upper_bound(base_model)
    soc_soft_hi = soft_soc_upper_bound(base_model)
    soc0_seed = float(np.clip(inverse_ocv_lookup(ocv_df, v_start), 0.60, soc0_hi))
    v_obs = use_df["battery_voltage_v"].to_numpy(dtype=float)
    valid_mask = valid.to_numpy(dtype=bool)
    rest_mask, rest_soc_obs = rest_soc_targets(use_df, ocv_df)
    terminal_mask = terminal_anchor_window(use_df, float(terminal_anchor["s_km"])) if terminal_anchor else np.zeros(len(use_df), dtype=bool)
    stage_masks = stage_anchor_windows(use_df, stage_anchors)
    dcir_indices, dcir_observed_ohm = dcir_observations(use_df)

    def objective(x: np.ndarray) -> float:
        soc0, e_nom_wh, rint_scale, r_line_ohm, eta_charge = [float(v) for v in x]
        soc_arr, v_pred = battery_replay_voltage(
            use_df,
            ocv_df,
            base_model,
            soc0,
            e_nom_wh,
            rint_scale,
            r_line_ohm,
            eta_charge,
        )
        resid = v_obs[valid_mask] - v_pred[valid_mask]
        huber_delta = 3.0
        huber = np.where(np.abs(resid) <= huber_delta, 0.5 * resid ** 2, huber_delta * (np.abs(resid) - 0.5 * huber_delta))
        prior = battery_prior_penalty(soc0_seed, x)
        dcir_penalty = dcir_log_likelihood_penalty(
            use_df,
            soc_arr,
            base_model,
            rint_scale,
            r_line_ohm,
            dcir_indices,
            dcir_observed_ohm,
        )
        if bool(base_model.p.rint_includes_series_path):
            # Five-second road-log steps mix polarization and timing error.
            # They may audit a pulse-identified R0 map, but must not move it.
            dcir_penalty = 0.0
        rest_penalty = 0.0
        if rest_mask.any():
            rest_err = (soc_arr[rest_mask] - rest_soc_obs[rest_mask]) / REST_SOC_SIGMA
            rest_penalty = 4.0 * float(np.mean(rest_err ** 2))
        stage_anchor_penalty = 0.0
        if stage_masks:
            anchor_terms = []
            for anchor, mask in zip(stage_anchors or [], stage_masks):
                if not np.any(mask):
                    continue
                soc_err = (float(np.nanmedian(soc_arr[mask])) - float(anchor.get("soc_target", np.nan))) / STAGE_ANCHOR_SOC_SIGMA
                v_err = (float(np.nanmedian(v_pred[mask])) - float(anchor.get("voltage_v", np.nan))) / STAGE_ANCHOR_VOLTAGE_SIGMA_V
                if np.isfinite(soc_err):
                    anchor_terms.append((soc_err ** 2) + (0.5 * v_err ** 2 if np.isfinite(v_err) else 0.0))
            if anchor_terms:
                stage_anchor_penalty = float(stage_anchor_weight) * float(np.mean(anchor_terms))
        terminal_penalty = 0.0
        if terminal_anchor and np.any(terminal_mask):
            soc_sigma = terminal_anchor_sigma(terminal_anchor, "soc_sigma", TERMINAL_SOC_SIGMA)
            voltage_sigma = terminal_anchor_sigma(
                terminal_anchor,
                "voltage_sigma_v",
                TERMINAL_VOLTAGE_SIGMA_V,
            )
            soc_err = (float(np.nanmedian(soc_arr[terminal_mask])) - float(terminal_anchor["soc_target"])) / soc_sigma
            v_err = (float(np.nanmedian(v_pred[terminal_mask])) - float(terminal_anchor["voltage_v"])) / voltage_sigma
            terminal_penalty = 40.0 * float(soc_err ** 2) + 4.0 * float(v_err ** 2)
        penalty = float(np.mean(np.maximum(0.0, soc_arr - soc_soft_hi) ** 2 + np.maximum(0.0, -0.02 - soc_arr) ** 2)) * 1.0e4
        return float(
            np.mean(huber)
            + prior
            + dcir_penalty
            + rest_penalty
            + stage_anchor_penalty
            + terminal_penalty
            + penalty
        )

    starts = make_battery_starts(soc0_seed, soc0_hi)[: max(1, int(restart_count))]
    pulse_identified_r0 = bool(base_model.p.rint_includes_series_path)
    if pulse_identified_r0:
        starts = [np.asarray(start, dtype=float).copy() for start in starts]
        for start in starts:
            start[2] = 1.0
            start[3] = 0.0
    bounds = [
        (max(0.80, soc0_seed - 0.04), min(soc0_hi, soc0_seed + 0.04)),
        (BATTERY_E_NOM_MIN_WH, BATTERY_E_NOM_MAX_WH),
        (1.0, 1.0) if pulse_identified_r0 else (BATTERY_RINT_SCALE_MIN, BATTERY_RINT_SCALE_MAX),
        (0.0, 0.0) if pulse_identified_r0 else (BATTERY_RLINE_MIN_OHM, BATTERY_RLINE_MAX_OHM),
        (BATTERY_ETA_CHARGE_MIN, BATTERY_ETA_CHARGE_MAX),
    ]
    best_x = None
    best_obj = float("inf")
    best_pred = None
    for restart_index, x0 in enumerate(starts, start=1):
        started = time.monotonic()
        print(
            f"[battery-fit] restart {restart_index}/{len(starts)} started (maxiter={int(maxiter)})",
            flush=True,
        )
        res = None
        try:
            res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": int(maxiter)})
        except Exception as exc:
            print(
                f"[battery-fit] restart {restart_index}/{len(starts)} failed "
                f"({type(exc).__name__}: {exc}); continuing",
                flush=True,
            )
        x, used_optimizer_iterate = finite_optimizer_candidate(res, x0)
        score = float(objective(x))
        print(
            f"[battery-fit] restart {restart_index}/{len(starts)} finished "
            f"(objective={score:.6g}, nit={int(getattr(res, 'nit', 0))}, "
            f"nfev={int(getattr(res, 'nfev', 0))}, success={bool(res is not None and res.success)}, "
            f"candidate_used={used_optimizer_iterate}, elapsed_s={time.monotonic() - started:.1f})",
            flush=True,
        )
        _, v_pred = battery_replay_voltage(use_df, ocv_df, base_model, float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]))
        if score < best_obj:
            best_obj = score
            best_x = x
            best_pred = v_pred

    assert best_x is not None and best_pred is not None
    resid = v_obs[valid_mask] - best_pred[valid_mask]
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return BatteryFitResult(
        soc0=float(best_x[0]),
        e_nom_wh=float(best_x[1]),
        rint_scale=float(best_x[2]),
        r_line_ohm=float(best_x[3]),
        eta_charge=float(best_x[4]),
        objective=float(best_obj),
        voltage_rmse_v=rmse,
    )


def unscaled_map_efficiency(
    base_model: SolarCarModel,
    v_ms: float,
    torque_nm: float,
    *,
    regen: bool = False,
) -> float:
    """Sample the physical map without inheriting a previous fitted scale."""
    mode = base_model._select_mode(float(v_ms), float(abs(torque_nm)))
    maps = base_model.maps_regen if regen else base_model.maps_drive
    v_grid, t_grid, values = maps.get(mode, maps["default"])
    return float(
        bilinear_interp(
            v_grid,
            t_grid,
            values,
            float(v_ms),
            float(abs(torque_nm)),
        )
    )


def motion_power_prediction(
    speed_kmh: float,
    slope_pct: float,
    headwind_ms: float,
    solar_power_w: float,
    base_model: SolarCarModel,
    cda: float,
    crr: float,
    p_aux_w: float,
    grade_scale: float,
    drive_eff_scale: float,
    acceleration_ms2: float = 0.0,
    regen_utilization: float = 1.0,
    ambient_temp_c: float | None = None,
    elevation_m: float = 0.0,
) -> float:
    v_ms = max(0.0, float(speed_kmh) / 3.6)
    v_rel = max(0.0, v_ms + float(headwind_ms))
    theta = math.atan((float(slope_pct) * float(grade_scale)) / 100.0)
    n_force = base_model.p.m * base_model.p.g * math.cos(theta)
    rho = base_model.air_density(ambient_temp_c, elevation_m)
    f_aero = 0.5 * rho * float(cda) * (v_rel ** 2)
    f_roll = float(crr) * n_force
    f_grade = base_model.p.m * base_model.p.g * math.sin(theta)
    p_inertia = base_model.p.m * float(acceleration_ms2) * v_ms
    p_mech = (f_aero + f_roll + f_grade) * v_ms + p_inertia
    if p_mech >= 0.0:
        t_m, _ = base_model.torque_from_mech(p_mech, v_ms)
        eff_base = unscaled_map_efficiency(base_model, v_ms, t_m)
        eff_drv = float(np.clip(eff_base * float(drive_eff_scale), 0.55, 0.99))
        p_el = p_mech / max(eff_drv * base_model.p.gear_eta * base_model.p.inverter_eta, 1.0e-6)
    else:
        t_m, _ = base_model.torque_from_mech(abs(p_mech), v_ms)
        eff_base = unscaled_map_efficiency(base_model, v_ms, t_m, regen=True)
        eff_reg = float(np.clip(eff_base * float(drive_eff_scale), 0.40, 0.95))
        p_el = (
            -float(np.clip(regen_utilization, 0.0, 1.0))
            * eff_reg
            * base_model.p.gear_eta
            * base_model.p.inverter_eta
            * abs(p_mech)
        )
    return float(p_el + float(p_aux_w) - float(solar_power_w))


def fit_regen_utilization(
    fit_df: pd.DataFrame,
    base_model: SolarCarModel,
    mot: MotionFitResult,
    *,
    fit_stride: int = 1,
    min_regen_potential_w: float = 80.0,
) -> MotionFitResult:
    """Fit actual regen use separately from conversion efficiency.

    For negative mechanical power the pack-power prediction is affine in this
    utilization. A bounded robust scalar fit cannot invent energy or absorb
    positive-traction resistance into the regen efficiency map.
    """
    mask = (
        (~fit_df["exclude_power_fit"])
        & (fit_df["speed_kmh"] >= 12.0)
        & np.isfinite(fit_df["battery_power_w_obs"])
        & np.isfinite(fit_df["solar_power_w_model"])
    )
    work = fit_df.loc[mask].iloc[:: max(1, int(fit_stride))].reset_index(drop=True)
    if work.empty:
        return MotionFitResult(**{
            **mot.__dict__,
            "regen_sample_count": 0,
            "regen_fit_rmse_w": float("nan"),
        })

    no_regen = []
    full_regen = []
    for row in work.itertuples(index=False):
        common = (
            row.speed_kmh,
            row.slope_pct,
            row.headwind_archive_ms * float(mot.headwind_gain),
            float(row.solar_power_w_model),
            base_model,
            mot.cda,
            mot.crr,
            mot.p_aux_w,
            mot.grade_scale,
            mot.drive_eff_scale,
            float(getattr(row, "accel_ms2", 0.0)),
        )
        atmosphere = {
            "ambient_temp_c": float(getattr(row, "Tamb_archive_C", 25.0)),
            "elevation_m": float(getattr(row, "alt_m", 0.0)),
        }
        no_regen.append(motion_power_prediction(*common, regen_utilization=0.0, **atmosphere))
        full_regen.append(motion_power_prediction(*common, regen_utilization=1.0, **atmosphere))
    no_regen_arr = np.asarray(no_regen, dtype=float)
    full_regen_arr = np.asarray(full_regen, dtype=float)
    potential = no_regen_arr - full_regen_arr
    observable = np.isfinite(potential) & (potential >= float(min_regen_potential_w))
    sample_count = int(np.sum(observable))
    if sample_count < 12:
        return MotionFitResult(**{
            **mot.__dict__,
            "regen_utilization": 0.0,
            "regen_sample_count": sample_count,
            "regen_fit_rmse_w": float("nan"),
        })

    observed = work["battery_power_w_obs"].to_numpy(dtype=float)[observable]
    base = no_regen_arr[observable]
    gain = potential[observable]

    def objective(utilization: float) -> float:
        residual = observed - (base - float(utilization) * gain)
        delta = 200.0
        absolute = np.abs(residual)
        huber = np.where(
            absolute <= delta,
            0.5 * residual ** 2,
            delta * (absolute - 0.5 * delta),
        )
        return float(np.mean(huber))

    result = minimize_scalar(
        objective,
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1.0e-5, "maxiter": 120},
    )
    utilization = float(np.clip(result.x if result.success else 0.0, 0.0, 1.0))
    residual = observed - (base - utilization * gain)
    return MotionFitResult(**{
        **mot.__dict__,
        "regen_utilization": utilization,
        "regen_sample_count": sample_count,
        "regen_fit_rmse_w": float(np.sqrt(np.mean(residual ** 2))),
    })


def initial_motion_guess(fit_df: pd.DataFrame, base_model: SolarCarModel) -> np.ndarray:
    return np.array(
        [
            MOTION_PRIOR_CDA,
            MOTION_PRIOR_CRR,
            MOTION_PRIOR_P_AUX_W,
            0.90,
            MOTION_PRIOR_DRIVE_EFF_SCALE,
            MOTION_PRIOR_HEADWIND_GAIN,
        ],
        dtype=float,
    )


def fit_motion_parameters(
    fit_df: pd.DataFrame,
    base_model: SolarCarModel,
    *,
    restart_count: int = MOTION_RESTART_COUNT,
    maxiter: int = MOTION_FIT_MAXITER,
    fit_stride: int = 1,
) -> MotionFitResult:
    mask = (
        (~fit_df["exclude_power_fit"])
        & (fit_df["speed_kmh"] >= 12.0)
        & np.isfinite(fit_df["battery_power_w_obs"])
        & np.isfinite(fit_df["solar_power_w_model"])
    )
    work = fit_df.loc[mask].iloc[:: max(1, int(fit_stride))].reset_index(drop=True)
    solar_model = work["solar_power_w_model"].clip(lower=0.0).to_numpy(dtype=float)
    x0 = initial_motion_guess(fit_df, base_model)
    bounds = [
        (0.07, 0.15),
        (0.002, 0.02),
        (10.0, 40.0),
        (0.65, 1.15),
        (0.85, 1.12),
        (0.0, 0.40),
    ]
    starts = make_motion_starts(x0)[: max(1, int(restart_count))]

    def objective(x: np.ndarray) -> float:
        preds = np.array(
            [
                motion_power_prediction(
                    row.speed_kmh,
                    row.slope_pct,
                    row.headwind_archive_ms * float(x[5]),
                    solar_w,
                    base_model,
                    x[0],
                    x[1],
                    x[2],
                    x[3],
                    x[4],
                    float(getattr(row, "accel_ms2", 0.0)),
                    ambient_temp_c=float(getattr(row, "Tamb_archive_C", 25.0)),
                    elevation_m=float(getattr(row, "alt_m", 0.0)),
                )
                for row, solar_w in zip(work.itertuples(index=False), solar_model)
            ],
            dtype=float,
        )
        resid = work["battery_power_w_obs"].to_numpy(dtype=float) - preds
        delta = 200.0
        huber = np.where(np.abs(resid) <= delta, 0.5 * resid ** 2, delta * (np.abs(resid) - 0.5 * delta))
        prior = motion_prior_penalty(x)
        return float(np.mean(huber) + prior)

    best_x = None
    best_obj = float("inf")
    for restart_index, start in enumerate(starts, start=1):
        started = time.monotonic()
        print(
            f"[motion-fit] restart {restart_index}/{len(starts)} started (maxiter={int(maxiter)})",
            flush=True,
        )
        res = None
        try:
            res = minimize(objective, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": int(maxiter)})
        except Exception as exc:
            print(
                f"[motion-fit] restart {restart_index}/{len(starts)} failed "
                f"({type(exc).__name__}: {exc}); continuing",
                flush=True,
            )
        x, used_optimizer_iterate = finite_optimizer_candidate(res, start)
        score = float(objective(x))
        print(
            f"[motion-fit] restart {restart_index}/{len(starts)} finished "
            f"(objective={score:.6g}, nit={int(getattr(res, 'nit', 0))}, "
            f"nfev={int(getattr(res, 'nfev', 0))}, success={bool(res is not None and res.success)}, "
            f"candidate_used={used_optimizer_iterate}, elapsed_s={time.monotonic() - started:.1f})",
            flush=True,
        )
        if score < best_obj:
            best_obj = score
            best_x = x

    assert best_x is not None
    x = best_x
    preds = np.array(
        [
            motion_power_prediction(
                row.speed_kmh,
                row.slope_pct,
                row.headwind_archive_ms * float(x[5]),
                solar_w,
                base_model,
                x[0],
                x[1],
                x[2],
                x[3],
                x[4],
                float(getattr(row, "accel_ms2", 0.0)),
                ambient_temp_c=float(getattr(row, "Tamb_archive_C", 25.0)),
                elevation_m=float(getattr(row, "alt_m", 0.0)),
            )
            for row, solar_w in zip(work.itertuples(index=False), solar_model)
        ],
        dtype=float,
    )
    resid = work["battery_power_w_obs"].to_numpy(dtype=float) - preds
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    sigma = float(np.std(resid, ddof=1)) if len(resid) >= 2 else rmse
    mot = MotionFitResult(
        cda=float(x[0]),
        crr=float(x[1]),
        p_aux_w=float(x[2]),
        grade_scale=float(x[3]),
        drive_eff_scale=float(x[4]),
        headwind_gain=float(x[5]),
        objective=best_obj,
        power_rmse_w=rmse,
        residual_sigma_w=sigma,
    )
    mot = fit_regen_utilization(work, base_model, mot)
    preds = np.array(
        [
            motion_power_prediction(
                row.speed_kmh,
                row.slope_pct,
                row.headwind_archive_ms * float(mot.headwind_gain),
                solar_w,
                base_model,
                mot.cda,
                mot.crr,
                mot.p_aux_w,
                mot.grade_scale,
                mot.drive_eff_scale,
                float(getattr(row, "accel_ms2", 0.0)),
                regen_utilization=mot.regen_utilization,
                ambient_temp_c=float(getattr(row, "Tamb_archive_C", 25.0)),
                elevation_m=float(getattr(row, "alt_m", 0.0)),
            )
            for row, solar_w in zip(work.itertuples(index=False), solar_model)
        ],
        dtype=float,
    )
    resid = work["battery_power_w_obs"].to_numpy(dtype=float) - preds
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    return MotionFitResult(**{
        **mot.__dict__,
        "power_rmse_w": rmse,
        "residual_sigma_w": float(np.std(resid, ddof=1)) if len(resid) >= 2 else rmse,
    })


def joint_refine_parameters(
    fit_df: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    batt_init: BatteryFitResult,
    mot_init: MotionFitResult,
    *,
    terminal_anchor: Dict[str, float] | None = None,
    stage_anchors: List[Dict[str, float]] | None = None,
    stage_anchor_weight: float = 10.0,
    restart_count: int = JOINT_RESTART_COUNT,
    random_start_count: int = JOINT_RANDOM_START_COUNT,
    local_topk: int = JOINT_LOCAL_TOPK,
    maxiter: int = JOINT_FIT_MAXITER,
    fit_stride: int = 1,
) -> Tuple[BatteryFitResult, MotionFitResult, Dict[str, float]]:
    stride = max(1, int(fit_stride))
    work = fit_df.iloc[::stride].reset_index(drop=True).copy()
    valid_voltage = (
        (~work["exclude_voltage_fit"])
        & np.isfinite(work["battery_voltage_v"])
        & (work["battery_voltage_v"] >= INVALID_PACK_VOLTAGE_MIN_V)
    ).to_numpy(dtype=bool)
    valid_power = (
        (~work["exclude_power_fit"])
        & np.isfinite(work["battery_power_w_obs"])
        & np.isfinite(work["solar_power_w_model"])
        & (work["speed_kmh"] >= 12.0)
    ).to_numpy(dtype=bool)
    rest_mask, rest_soc_obs = rest_soc_targets(work, ocv_df)
    if not valid_voltage.any() or not valid_power.any():
        return batt_init, mot_init, {
            "objective": float("nan"),
            "restart_count": 0,
            "maxiter": int(maxiter),
            "rest_soc_points": int(rest_mask.sum()),
            "accepted": False,
            "fit_stride": stride,
        }

    baseline_df = work.copy()
    baseline_df["headwind_effective_ms"] = baseline_df["headwind_archive_ms"] * float(mot_init.headwind_gain)
    baseline_replay = joint_replay(
        baseline_df,
        ocv_df,
        base_model,
        batt_init,
        mot_init,
        battery_source="observed",
    )
    baseline_vehicle_replay = joint_replay(
        baseline_df,
        ocv_df,
        base_model,
        batt_init,
        mot_init,
        battery_source="predicted",
    )
    baseline_metrics = metrics_from_replay(baseline_replay)

    v_start = float(work.loc[valid_voltage, "battery_voltage_v"].iloc[0])
    soc0_hi = soc_fit_upper_bound(base_model)
    soc_soft_hi = soft_soc_upper_bound(base_model)
    soc0_seed = float(np.clip(inverse_ocv_lookup(ocv_df, v_start), 0.60, soc0_hi))
    bounds = [
        (max(0.80, soc0_seed - 0.04), min(soc0_hi, soc0_seed + 0.04)),
        (BATTERY_E_NOM_MIN_WH, BATTERY_E_NOM_MAX_WH),
        (1.0, 1.0) if bool(base_model.p.rint_includes_series_path) else (BATTERY_RINT_SCALE_MIN, BATTERY_RINT_SCALE_MAX),
        (0.0, 0.0) if bool(base_model.p.rint_includes_series_path) else (BATTERY_RLINE_MIN_OHM, BATTERY_RLINE_MAX_OHM),
        (BATTERY_ETA_CHARGE_MIN, BATTERY_ETA_CHARGE_MAX),
        (0.07, 0.15),
        (0.002, 0.02),
        (10.0, 40.0),
        (0.65, 1.15),
        (0.85, 1.12),
        (0.0, 0.40),
    ]
    x_stage = np.array(
        [
            batt_init.soc0,
            batt_init.e_nom_wh,
            batt_init.rint_scale,
            batt_init.r_line_ohm,
            batt_init.eta_charge,
            mot_init.cda,
            mot_init.crr,
            mot_init.p_aux_w,
            mot_init.grade_scale,
            mot_init.drive_eff_scale,
            mot_init.headwind_gain,
        ],
        dtype=float,
    )
    starts = [
        x_stage,
        x_stage * np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.98, 1.05, 1.0, 0.95, 0.98, 0.90], dtype=float),
        x_stage * np.array([1.0, 1.0, 1.08, 1.05, 0.995, 1.02, 0.95, 1.0, 1.05, 1.02, 1.10], dtype=float),
        np.array([soc0_seed, BATTERY_PRIOR_E_NOM_WH, 1.40, 0.015, 0.955, 0.110, 0.0060, 21.0, 1.00, 1.02, 0.12], dtype=float),
        np.array([min(soc0_hi, soc0_seed + 0.02), 2960.0, 1.80, 0.022, 0.948, 0.105, 0.0090, 22.0, 0.85, 0.97, 0.09], dtype=float),
        np.array([max(0.88, soc0_seed - 0.01), 3060.0, 1.10, 0.010, 0.975, 0.115, 0.0055, 20.5, 1.05, 1.04, 0.16], dtype=float),
    ][: max(1, int(restart_count))]

    rng = np.random.default_rng(20260708)
    seed_pool = [clip_to_bounds_vec(start, bounds) for start in starts]
    random_noise = np.array([0.015, 90.0, 0.18, 0.0045, 0.008, 0.008, 0.0018, 1.6, 0.08, 0.03, 0.04], dtype=float)
    while len(seed_pool) < max(1, int(random_start_count)):
        base = seed_pool[int(rng.integers(0, len(seed_pool)))]
        candidate = base + rng.normal(size=len(base)) * random_noise
        candidate = clip_to_bounds_vec(candidate, bounds)
        seed_pool.append(candidate)

    anchor_scale = np.array([0.02, 160.0, 0.35, 0.010, 0.020, 0.012, 0.0025, 3.0, 0.10, 0.05, 0.05], dtype=float)
    terminal_mask = terminal_anchor_window(work, float(terminal_anchor["s_km"])) if terminal_anchor else np.zeros(len(work), dtype=bool)
    stage_masks = stage_anchor_windows(work, stage_anchors)
    dcir_indices, dcir_observed_ohm = dcir_observations(work)
    progress_state: Dict[str, float] | None = None

    def distance_energy_rmse_wh(residual_w: np.ndarray) -> float:
        mask = valid_power & np.isfinite(residual_w)
        if int(mask.sum()) < 3:
            return float("nan")
        time_utc = pd.to_datetime(work.loc[mask, "time_utc"], format="mixed", utc=True, errors="coerce")
        progress = pd.to_numeric(work.loc[mask, "s_km"], errors="coerce").to_numpy(dtype=float)
        residual = np.asarray(residual_w, dtype=float)[mask]
        finite = time_utc.notna().to_numpy(dtype=bool) & np.isfinite(progress) & np.isfinite(residual)
        if int(finite.sum()) < 3:
            return float("nan")
        time_utc = time_utc[finite]
        progress = np.maximum.accumulate(progress[finite])
        residual = residual[finite]
        dt_sec = time_utc.diff().dt.total_seconds().to_numpy(dtype=float)
        usable_dt = dt_sec[np.isfinite(dt_sec) & (dt_sec > 0.0) & (dt_sec <= 300.0)]
        fallback_dt = float(np.median(usable_dt)) if usable_dt.size else float(FIT_RESAMPLE_SEC)
        dt_sec = np.where(
            np.isfinite(dt_sec) & (dt_sec > 0.0) & (dt_sec <= 300.0),
            dt_sec,
            fallback_dt,
        )
        cumulative_error_wh = np.cumsum(residual * dt_sec / 3600.0)
        unique_progress, reverse_index = np.unique(progress[::-1], return_index=True)
        last_index = len(progress) - 1 - reverse_index
        unique_energy = cumulative_error_wh[last_index]
        valid_window = progress >= unique_progress[0] + JOINT_OBJECTIVE_DISTANCE_ENERGY_WINDOW_KM
        if not np.any(valid_window) or len(unique_progress) < 2:
            return float("nan")
        start_energy = np.interp(
            progress[valid_window] - JOINT_OBJECTIVE_DISTANCE_ENERGY_WINDOW_KM,
            unique_progress,
            unique_energy,
        )
        window_error = cumulative_error_wh[valid_window] - start_energy
        return float(np.sqrt(np.mean(np.square(window_error))))

    def objective(x: np.ndarray) -> float:
        batt_x = np.asarray(x[:5], dtype=float)
        mot_x = np.asarray(x[5:], dtype=float)
        use_df = work.copy()
        use_df["headwind_effective_ms"] = use_df["headwind_archive_ms"] * float(mot_x[5])
        batt_candidate = BatteryFitResult(
            soc0=float(batt_x[0]),
            e_nom_wh=float(batt_x[1]),
            rint_scale=float(batt_x[2]),
            r_line_ohm=float(batt_x[3]),
            eta_charge=float(batt_x[4]),
            objective=0.0,
            voltage_rmse_v=0.0,
        )
        mot_candidate = MotionFitResult(
            cda=float(mot_x[0]),
            crr=float(mot_x[1]),
            p_aux_w=float(mot_x[2]),
            grade_scale=float(mot_x[3]),
            drive_eff_scale=float(mot_x[4]),
            headwind_gain=float(mot_x[5]),
            objective=0.0,
            power_rmse_w=0.0,
            residual_sigma_w=0.0,
            regen_utilization=float(mot_init.regen_utilization),
            regen_sample_count=int(mot_init.regen_sample_count),
            regen_fit_rmse_w=float(mot_init.regen_fit_rmse_w),
        )
        replay = joint_replay_core(
            use_df,
            ocv_df,
            base_model,
            batt_candidate,
            mot_candidate,
            return_dataframe=False,
            battery_source="observed",
        )
        vehicle_replay = joint_replay_core(
            use_df,
            ocv_df,
            base_model,
            batt_candidate,
            mot_candidate,
            return_dataframe=False,
            battery_source="predicted",
        )
        rp = replay["battery_power_w_obs"][valid_power] - replay["battery_power_w_pred"][valid_power]
        rv = replay["battery_voltage_v_obs"][valid_voltage] - replay["battery_voltage_v_pred"][valid_voltage]
        power_rmse = float(np.sqrt(np.mean(rp ** 2)))
        power_bias = float(np.mean(rp))
        voltage_rmse = float(np.sqrt(np.mean(rv ** 2)))
        energy_rmse_25km = distance_energy_rmse_wh(
            replay["battery_power_w_obs"] - replay["battery_power_w_pred"]
        )
        energy_penalty = (
            JOINT_OBJECTIVE_DISTANCE_ENERGY_WEIGHT
            * (energy_rmse_25km / JOINT_OBJECTIVE_DISTANCE_ENERGY_SCALE_WH) ** 2
            if np.isfinite(energy_rmse_25km)
            else 0.0
        )
        rest_penalty = 0.0
        dcir_penalty = dcir_log_likelihood_penalty(
            work,
            replay["soc_pred"],
            base_model,
            float(batt_x[2]),
            float(batt_x[3]),
            dcir_indices,
            dcir_observed_ohm,
        )
        if rest_mask.any():
            rest_err = (replay["soc_pred"][rest_mask] - rest_soc_obs[rest_mask]) / REST_SOC_SIGMA
            rest_penalty = 6.0 * float(np.mean(rest_err ** 2))
        stage_anchor_penalty = 0.0
        if stage_masks:
            anchor_terms = []
            for anchor, mask in zip(stage_anchors or [], stage_masks):
                if not np.any(mask):
                    continue
                soc_err = (float(np.nanmedian(vehicle_replay["soc_pred"][mask])) - float(anchor.get("soc_target", np.nan))) / STAGE_ANCHOR_SOC_SIGMA
                v_err = (
                    float(np.nanmedian(vehicle_replay["battery_voltage_v_pred"][mask])) - float(anchor.get("voltage_v", np.nan))
                ) / STAGE_ANCHOR_VOLTAGE_SIGMA_V
                if np.isfinite(soc_err):
                    anchor_terms.append((soc_err ** 2) + (0.5 * v_err ** 2 if np.isfinite(v_err) else 0.0))
            if anchor_terms:
                stage_anchor_penalty = float(stage_anchor_weight) * float(np.mean(anchor_terms))
        terminal_penalty = 0.0
        if terminal_anchor and np.any(terminal_mask):
            soc_sigma = terminal_anchor_sigma(terminal_anchor, "soc_sigma", TERMINAL_SOC_SIGMA)
            voltage_sigma = terminal_anchor_sigma(
                terminal_anchor,
                "voltage_sigma_v",
                TERMINAL_VOLTAGE_SIGMA_V,
            )
            battery_soc_err = (float(np.nanmedian(replay["soc_pred"][terminal_mask])) - float(terminal_anchor["soc_target"])) / soc_sigma
            battery_v_err = (float(np.nanmedian(replay["battery_voltage_v_pred"][terminal_mask])) - float(terminal_anchor["voltage_v"])) / voltage_sigma
            vehicle_soc_err = (float(np.nanmedian(vehicle_replay["soc_pred"][terminal_mask])) - float(terminal_anchor["soc_target"])) / soc_sigma
            vehicle_v_err = (float(np.nanmedian(vehicle_replay["battery_voltage_v_pred"][terminal_mask])) - float(terminal_anchor["voltage_v"])) / voltage_sigma
            terminal_penalty = (
                25.0 * float(battery_soc_err ** 2)
                + 3.0 * float(battery_v_err ** 2)
                + 120.0 * float(vehicle_soc_err ** 2)
                + 12.0 * float(vehicle_v_err ** 2)
            )
        soc_bounds = vehicle_replay["soc_pred"]
        bound_penalty = 4.0e3 * float(np.mean(np.maximum(0.0, soc_bounds - soc_soft_hi) ** 2 + np.maximum(0.0, -0.02 - soc_bounds) ** 2))
        prior = battery_prior_penalty(soc0_seed, batt_x) + motion_prior_penalty(mot_x)
        stage_anchor = JOINT_OBJECTIVE_STAGE_ANCHOR_WEIGHT * float(np.mean(((x - x_stage) / anchor_scale) ** 2))
        score = float(
            JOINT_OBJECTIVE_POWER_WEIGHT * (power_rmse / 180.0) ** 2
            + JOINT_OBJECTIVE_VOLTAGE_WEIGHT * (voltage_rmse / 4.0) ** 2
            + JOINT_OBJECTIVE_POWER_BIAS_WEIGHT * (power_bias / 75.0) ** 2
            + energy_penalty
            + rest_penalty
            + dcir_penalty
            + stage_anchor_penalty
            + terminal_penalty
            + prior
            + stage_anchor
            + bound_penalty
        )
        if progress_state is not None:
            progress_state["nfev"] += 1.0
            progress_state["best"] = min(progress_state["best"], score)
            nfev = int(progress_state["nfev"])
            if nfev == 1 or nfev % 100 == 0:
                print(
                    "[joint-fit] local optimization "
                    f"{int(progress_state['index'])}/{int(progress_state['count'])} heartbeat "
                    f"(nfev={nfev}, best={progress_state['best']:.6g}, "
                    f"elapsed_s={time.monotonic() - progress_state['started']:.1f})",
                    flush=True,
                )
        return score

    baseline_objective = float(objective(x_stage))
    best_x = None
    best_obj = float("inf")
    print(
        "[joint-fit] ranking "
        f"{len(seed_pool)} seeds on {len(work)} samples "
        f"(baseline objective={baseline_objective:.6g})",
        flush=True,
    )
    seed_rank = sorted(((float(objective(seed)), seed) for seed in seed_pool), key=lambda item: item[0])
    local_starts = [seed.copy() for _, seed in seed_rank[: min(max(1, int(local_topk)), len(seed_rank))]]
    requested_parallel_workers = max(
        1, int(os.environ.get("MPCEMS_JOINT_PARALLEL_WORKERS", "1") or 1)
    )
    use_fork_parallel = bool(
        os.name == "posix"
        and requested_parallel_workers > 1
        and len(local_starts) > 1
    )
    parallel_results: list[dict] | None = None
    if use_fork_parallel:
        worker_count = min(requested_parallel_workers, len(local_starts))
        print(
            "[joint-fit] fork-parallel local optimization "
            f"enabled (workers={worker_count}, starts={len(local_starts)})",
            flush=True,
        )
        global _FORK_JOINT_OBJECTIVE
        _FORK_JOINT_OBJECTIVE = objective
        payloads = [
            (index, len(local_starts), start, bounds, int(maxiter))
            for index, start in enumerate(local_starts, start=1)
        ]
        try:
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=mp.get_context("fork"),
            ) as executor:
                parallel_results = list(executor.map(_fork_joint_minimize, payloads))
        finally:
            _FORK_JOINT_OBJECTIVE = None

    if parallel_results is not None:
        for result in sorted(parallel_results, key=lambda row: int(row["index"])):
            if result["error"]:
                print(
                    "[joint-fit] local optimization "
                    f"{result['index']}/{len(local_starts)} failed ({result['error']}); "
                    "keeping the start point",
                    flush=True,
                )
            print(
                "[joint-fit] local optimization "
                f"{result['index']}/{len(local_starts)} finished "
                f"(objective={result['score']:.6g}, nit={result['nit']}, "
                f"nfev={result['nfev']}, success={result['success']}, "
                f"candidate_used={result['candidate_used']})",
                flush=True,
            )
            if float(result["score"]) < best_obj:
                best_obj = float(result["score"])
                best_x = np.asarray(result["x"], dtype=float)

    for start_index, start in ([] if parallel_results is not None else enumerate(local_starts, start=1)):
        start_score = float(objective(start))
        print(
            "[joint-fit] local optimization "
            f"{start_index}/{len(local_starts)} started "
            f"(objective={start_score:.6g}, maxiter={int(maxiter)})",
            flush=True,
        )
        progress_state = {
            "index": float(start_index),
            "count": float(len(local_starts)),
            "nfev": 0.0,
            "best": float(start_score),
            "started": time.monotonic(),
        }
        res = None
        try:
            res = minimize(objective, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": int(maxiter)})
        except Exception as exc:
            print(
                "[joint-fit] local optimization "
                f"{start_index}/{len(local_starts)} failed ({type(exc).__name__}: {exc}); "
                "keeping the start point and continuing",
                flush=True,
            )
        finally:
            progress_state = None
        x, used_optimizer_iterate = finite_optimizer_candidate(res, start)
        score = float(objective(x))
        print(
            "[joint-fit] local optimization "
            f"{start_index}/{len(local_starts)} finished "
            f"(objective={score:.6g}, nit={int(getattr(res, 'nit', 0))}, "
            f"nfev={int(getattr(res, 'nfev', 0))}, success={bool(res is not None and res.success)}, "
            f"candidate_used={used_optimizer_iterate})",
            flush=True,
        )
        if score < best_obj:
            best_obj = score
            best_x = x

    assert best_x is not None
    batt_x = np.asarray(best_x[:5], dtype=float)
    mot_x = np.asarray(best_x[5:], dtype=float)
    use_df = work.copy()
    use_df["headwind_effective_ms"] = use_df["headwind_archive_ms"] * float(mot_x[5])
    replay = joint_replay(
        use_df,
        ocv_df,
        base_model,
        BatteryFitResult(float(batt_x[0]), float(batt_x[1]), float(batt_x[2]), float(batt_x[3]), float(batt_x[4]), 0.0, 0.0),
        MotionFitResult(
            float(mot_x[0]), float(mot_x[1]), float(mot_x[2]), float(mot_x[3]),
            float(mot_x[4]), float(mot_x[5]), 0.0, 0.0, 0.0,
            regen_utilization=float(mot_init.regen_utilization),
            regen_sample_count=int(mot_init.regen_sample_count),
            regen_fit_rmse_w=float(mot_init.regen_fit_rmse_w),
        ),
        battery_source="observed",
    )
    metrics = metrics_from_replay(replay)
    rp = replay.loc[valid_power, "battery_power_w_obs"].to_numpy(dtype=float) - replay.loc[valid_power, "battery_power_w_pred"].to_numpy(dtype=float)
    sigma = float(np.std(rp, ddof=1)) if len(rp) >= 2 else float(np.sqrt(np.mean(rp ** 2)))
    batt = BatteryFitResult(
        soc0=float(batt_x[0]),
        e_nom_wh=float(batt_x[1]),
        rint_scale=float(batt_x[2]),
        r_line_ohm=float(batt_x[3]),
        eta_charge=float(batt_x[4]),
        objective=float(best_obj),
        voltage_rmse_v=float(metrics.get("voltage_rmse_fit_window_v", metrics["voltage_rmse_clean_v"])),
    )
    mot = MotionFitResult(
        cda=float(mot_x[0]),
        crr=float(mot_x[1]),
        p_aux_w=float(mot_x[2]),
        grade_scale=float(mot_x[3]),
        drive_eff_scale=float(mot_x[4]),
        headwind_gain=float(mot_x[5]),
        objective=float(best_obj),
        power_rmse_w=float(metrics.get("power_rmse_fit_window_w", metrics["power_rmse_clean_w"])),
        residual_sigma_w=sigma,
        regen_utilization=float(mot_init.regen_utilization),
        regen_sample_count=int(mot_init.regen_sample_count),
        regen_fit_rmse_w=float(mot_init.regen_fit_rmse_w),
    )
    mot = fit_regen_utilization(work, base_model, mot)
    replay = joint_replay(use_df, ocv_df, base_model, batt, mot, battery_source="observed")
    vehicle_replay = joint_replay(use_df, ocv_df, base_model, batt, mot, battery_source="predicted")
    metrics = metrics_from_replay(replay)
    rp = (
        replay.loc[valid_power, "battery_power_w_obs"].to_numpy(dtype=float)
        - replay.loc[valid_power, "battery_power_w_pred"].to_numpy(dtype=float)
    )
    sigma = float(np.std(rp, ddof=1)) if len(rp) >= 2 else float(np.sqrt(np.mean(rp ** 2)))
    mot = MotionFitResult(**{
        **mot.__dict__,
        "power_rmse_w": float(metrics.get("power_rmse_fit_window_w", metrics["power_rmse_clean_w"])),
        "residual_sigma_w": sigma,
    })
    baseline_score = float(baseline_metrics.get("power_rmse_fit_window_w", baseline_metrics["power_rmse_clean_w"])) + 18.0 * float(
        baseline_metrics.get("voltage_rmse_fit_window_v", baseline_metrics["voltage_rmse_clean_v"])
    )
    candidate_score = float(metrics.get("power_rmse_fit_window_w", metrics["power_rmse_clean_w"])) + 18.0 * float(
        metrics.get("voltage_rmse_fit_window_v", metrics["voltage_rmse_clean_v"])
    )
    baseline_power_rmse = float(baseline_metrics.get("power_rmse_fit_window_w", baseline_metrics["power_rmse_clean_w"]))
    baseline_voltage_rmse = float(baseline_metrics.get("voltage_rmse_fit_window_v", baseline_metrics["voltage_rmse_clean_v"]))
    candidate_power_rmse = float(metrics.get("power_rmse_fit_window_w", metrics["power_rmse_clean_w"]))
    candidate_voltage_rmse = float(metrics.get("voltage_rmse_fit_window_v", metrics["voltage_rmse_clean_v"]))
    baseline_terminal_err = float("nan")
    candidate_terminal_err = float("nan")
    if terminal_anchor and np.any(terminal_mask):
        baseline_terminal_err = float(np.nanmedian(np.abs(baseline_vehicle_replay.loc[terminal_mask, "soc_pred"].to_numpy(dtype=float) - float(terminal_anchor["soc_target"]))))
        candidate_terminal_err = float(np.nanmedian(np.abs(vehicle_replay.loc[terminal_mask, "soc_pred"].to_numpy(dtype=float) - float(terminal_anchor["soc_target"]))))
    terminal_ok = True
    if np.isfinite(candidate_terminal_err):
        terminal_ok = candidate_terminal_err <= max(0.04, baseline_terminal_err - 0.01 if np.isfinite(baseline_terminal_err) else 0.04)
    accepted = (
        (best_obj < baseline_objective - 1.0e-3 and candidate_power_rmse <= baseline_power_rmse + JOINT_ACCEPT_POWER_RMSE_MARGIN_W)
        or (candidate_score < baseline_score - 1.0 and candidate_power_rmse <= baseline_power_rmse + JOINT_ACCEPT_POWER_RMSE_MARGIN_W)
        or (
            candidate_power_rmse <= baseline_power_rmse - 4.0
            and candidate_voltage_rmse <= baseline_voltage_rmse + JOINT_ACCEPT_VOLTAGE_RMSE_MARGIN_V
        )
    ) and terminal_ok
    if not accepted:
        return batt_init, mot_init, {
            "objective": float(best_obj),
            "baseline_objective": float(baseline_objective),
            "restart_count": len(local_starts),
            "random_start_count": len(seed_pool),
            "maxiter": int(maxiter),
            "fit_stride": stride,
            "rest_soc_points": int(rest_mask.sum()),
            "power_rmse_fit_window_w": float(metrics.get("power_rmse_fit_window_w", float("nan"))),
            "voltage_rmse_fit_window_v": float(metrics.get("voltage_rmse_fit_window_v", float("nan"))),
            "final_soc_pred": float(metrics["final_soc_pred"]),
            "vehicle_final_soc_pred": float(vehicle_replay["soc_pred"].iloc[-1]),
            "accepted": False,
            "baseline_power_rmse_fit_window_w": float(
                baseline_metrics.get("power_rmse_fit_window_w", baseline_metrics["power_rmse_clean_w"])
            ),
            "baseline_voltage_rmse_fit_window_v": float(
                baseline_metrics.get("voltage_rmse_fit_window_v", baseline_metrics["voltage_rmse_clean_v"])
            ),
            "baseline_final_soc_pred": float(baseline_metrics["final_soc_pred"]),
            "baseline_terminal_soc_error": baseline_terminal_err,
            "candidate_terminal_soc_error": candidate_terminal_err,
        }
    return batt, mot, {
        "objective": float(best_obj),
        "baseline_objective": float(baseline_objective),
        "restart_count": len(local_starts),
        "random_start_count": len(seed_pool),
        "maxiter": int(maxiter),
        "fit_stride": stride,
        "rest_soc_points": int(rest_mask.sum()),
        "power_rmse_fit_window_w": float(metrics.get("power_rmse_fit_window_w", float("nan"))),
        "voltage_rmse_fit_window_v": float(metrics.get("voltage_rmse_fit_window_v", float("nan"))),
        "final_soc_pred": float(metrics["final_soc_pred"]),
        "vehicle_final_soc_pred": float(vehicle_replay["soc_pred"].iloc[-1]),
        "accepted": True,
        "baseline_power_rmse_fit_window_w": float(
            baseline_metrics.get("power_rmse_fit_window_w", baseline_metrics["power_rmse_clean_w"])
        ),
        "baseline_voltage_rmse_fit_window_v": float(
            baseline_metrics.get("voltage_rmse_fit_window_v", baseline_metrics["voltage_rmse_clean_v"])
        ),
        "baseline_final_soc_pred": float(baseline_metrics["final_soc_pred"]),
        "baseline_terminal_soc_error": baseline_terminal_err,
        "candidate_terminal_soc_error": candidate_terminal_err,
    }


def joint_replay_core(
    log_df: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    *,
    return_dataframe: bool,
    battery_source: str = "predicted",
):
    rows = [] if return_dataframe else None
    n = len(log_df)
    power_obs = np.empty(n, dtype=float)
    power_pred = np.empty(n, dtype=float)
    voltage_obs = np.empty(n, dtype=float)
    voltage_pred = np.empty(n, dtype=float)
    soc_pred = np.empty(n, dtype=float)
    ocv_soc = ocv_df["soc"].to_numpy(dtype=float)
    ocv_v_grid = ocv_df["ocv_v"].to_numpy(dtype=float)
    z = float(np.clip(batt.soc0, base_model.p.soc_min, base_model.p.soc_max))
    segment_starts = replay_segment_start_mask(log_df)
    polarization_v = 0.0
    for idx, row in enumerate(log_df.itertuples(index=False)):
        if idx > 0 and segment_starts[idx]:
            polarization_v = 0.0
            z = robust_segment_anchor_soc(
                log_df,
                idx,
                ocv_df,
                base_model,
                float(batt.rint_scale),
                float(batt.r_line_ohm),
                z,
            )
        solar_w = float(getattr(row, "solar_power_w_model"))
        headwind_ms = float(getattr(row, "headwind_effective_ms", getattr(row, "headwind_archive_ms")))
        p_pack_pred = motion_power_prediction(
            row.speed_kmh,
            row.slope_pct,
            headwind_ms,
            solar_w,
            base_model,
            mot.cda,
            mot.crr,
            mot.p_aux_w,
            mot.grade_scale,
            mot.drive_eff_scale,
            float(getattr(row, "accel_ms2", 0.0)),
            regen_utilization=mot.regen_utilization,
            ambient_temp_c=float(getattr(row, "Tamb_archive_C", 25.0)),
            elevation_m=float(getattr(row, "alt_m", 0.0)),
        )
        ocv_v = float(np.interp(z, ocv_soc, ocv_v_grid))
        temp_c = float(getattr(row, "Tamb_archive_C"))
        r_ohm = max(1.0e-5, batt.rint_scale * rint_lookup(base_model, temp_c, z) + batt.r_line_ohm)
        if battery_source == "observed":
            p_pack_step = float(row.battery_power_w_obs)
            i_pred = float(row.battery_current_a)
        elif battery_source == "predicted":
            p_pack_step = p_pack_pred
            effective_ocv_v = ocv_v - polarization_v
            disc = max(effective_ocv_v ** 2 - 4.0 * r_ohm * p_pack_pred, 0.0)
            i_pred = (effective_ocv_v - math.sqrt(disc)) / (2.0 * r_ohm)
        else:
            raise ValueError(f"unsupported battery_source: {battery_source}")
        v_pred_static = ocv_v - i_pred * r_ohm
        v_pred = v_pred_static - polarization_v
        power_obs[idx] = float(row.battery_power_w_obs)
        power_pred[idx] = p_pack_pred
        voltage_obs[idx] = float(row.battery_voltage_v)
        voltage_pred[idx] = v_pred
        soc_pred[idx] = z
        if return_dataframe:
            rows.append(
                {
                    "time_utc": row.time_utc,
                    "time_local": row.time_local,
                    "day": row.day,
                    "s_km": row.s_km,
                    "lat": row.lat,
                    "lon": row.lon,
                    "alt_m": float(getattr(row, "alt_m", 0.0)),
                    "speed_kmh": row.speed_kmh,
                    "accel_ms2": float(getattr(row, "accel_ms2", 0.0)),
                    "P_inertia_w": float(base_model.p.m * float(getattr(row, "accel_ms2", 0.0)) * max(0.0, float(row.speed_kmh) / 3.6)),
                    "slope_pct": row.slope_pct,
                    "headwind_ms": headwind_ms,
                    "air_density_kgm3": float(
                        base_model.air_density(
                            float(getattr(row, "Tamb_archive_C", 25.0)),
                            float(getattr(row, "alt_m", 0.0)),
                        )
                    ),
                    "GHI_archive": row.GHI_archive,
                    "GHI_effective": row.GHI_effective,
                    "Tamb_C": row.Tamb_archive_C,
                    "Tcell_C": row.Tcell_effective_C,
                    "solar_power_w_obs": row.solar_power_w_obs,
                    "solar_power_w_obs_raw": float(
                        getattr(row, "solar_power_w_obs_raw", row.solar_power_w_obs)
                    ),
                    "solar_measurement_gain_to_pack": float(
                        getattr(row, "solar_measurement_gain_to_pack", 1.0)
                    ),
                    "solar_power_w_model": solar_w,
                    "battery_power_w_obs": row.battery_power_w_obs,
                    "battery_power_w_pred": p_pack_pred,
                    "battery_current_a_obs": row.battery_current_a,
                    "battery_current_a_pred": i_pred,
                    "battery_voltage_v_obs": row.battery_voltage_v,
                    "battery_voltage_v_pred": v_pred,
                    "battery_voltage_v_pred_static": v_pred_static,
                    "battery_polarization_v": polarization_v,
                    "soc_pred": z,
                    "exclude_power_fit": row.exclude_power_fit,
                    "exclude_voltage_fit": row.exclude_voltage_fit,
                    "exclude_weather_fit": row.exclude_weather_fit,
                    "exclude_reason": row.exclude_reason,
                }
            )
        dt_sec = float(row.dt_sec)
        polarization_v = advance_polarization_voltage(
            base_model,
            polarization_v,
            i_pred,
            dt_sec,
            temp_c,
            z,
        )
        z = battery_soc_step(z, i_pred, dt_sec, batt.e_nom_wh, batt.eta_charge)
        z = float(np.clip(z, base_model.p.soc_min, base_model.p.soc_max))
    if return_dataframe:
        return pd.DataFrame(rows)
    return {
        "battery_power_w_obs": power_obs,
        "battery_power_w_pred": power_pred,
        "battery_voltage_v_obs": voltage_obs,
        "battery_voltage_v_pred": voltage_pred,
        "soc_pred": soc_pred,
    }


def joint_replay(
    log_df: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    *,
    battery_source: str = "predicted",
) -> pd.DataFrame:
    return joint_replay_core(
        log_df,
        ocv_df,
        base_model,
        batt,
        mot,
        return_dataframe=True,
        battery_source=battery_source,
    )


def resample_for_fit(log_df: pd.DataFrame) -> pd.DataFrame:
    work = log_df.copy()
    work = work.set_index(pd.to_datetime(work["time_utc"], format="mixed", utc=True))
    agg = {
        "day": "last",
        "s_km": "mean",
        "lat": "mean",
        "lon": "mean",
        "alt_m": "mean",
        "speed_kmh": "median",
        "slope_pct": "mean",
        "route_heading_deg": "mean",
        "solar_power_w_obs": "median",
        "battery_power_w_obs": "median",
        "battery_current_a": "median",
        "battery_voltage_v": "median",
        "dt_sec": "sum",
        "GHI_archive": "mean",
        "Tamb_archive_C": "mean",
        "headwind_archive_ms": "mean",
        "wind_speed_ms": "mean",
        "wind_dir_deg": "mean",
        "solar_power_w_model": "mean",
        "GHI_effective": "mean",
        "Tcell_effective_C": "mean",
        "exclude_power_fit": "max",
        "exclude_voltage_fit": "max",
        "exclude_weather_fit": "max",
    }
    if "solar_power_w_obs_smooth" in work.columns:
        agg["solar_power_w_obs_smooth"] = "median"
    if "solar_power_w_obs_raw" in work.columns:
        agg["solar_power_w_obs_raw"] = "median"
    if "solar_measurement_gain_to_pack" in work.columns:
        agg["solar_measurement_gain_to_pack"] = "median"
    if "accel_ms2" in work.columns:
        agg["accel_ms2"] = "median"
    if "headwind_effective_ms" in work.columns:
        agg["headwind_effective_ms"] = "mean"
    out = work.resample(f"{FIT_RESAMPLE_SEC}s").agg(agg).dropna(subset=["speed_kmh", "battery_voltage_v"])
    out = out.reset_index().rename(columns={"index": "time_utc"})
    out["time_local"] = out["time_utc"].dt.tz_convert(TIMEZONE_LOCAL)
    for col in ("exclude_power_fit", "exclude_voltage_fit", "exclude_weather_fit"):
        out[col] = out[col].fillna(False).astype(bool)
    out["exclude_reason"] = ""
    return out


def build_effective_weather(log_df: pd.DataFrame, base_model: SolarCarModel) -> pd.DataFrame:
    """Build an observed-PV diagnostic nowcast without making it a fit input."""
    work = log_df.copy()
    work["solar_power_w_obs"] = work["solar_power_w_obs"].clip(lower=0.0)
    work["solar_power_w_obs_smooth"] = smooth_series(work["solar_power_w_obs"], window=13)
    pv_model = []
    for row in work.itertuples(index=False):
        tcell = float(row.Tamb_archive_C) + PV_TCELL_SEED_GAIN * float(row.GHI_archive)
        pv_model.append(float(base_model.pv_power_mppt(float(row.GHI_archive), float(tcell))))
    work["solar_power_w_archive_model"] = np.asarray(pv_model, dtype=float)
    ratio = work["solar_power_w_obs_smooth"] / work["solar_power_w_archive_model"].clip(lower=20.0)
    ratio = ratio.where(~work["exclude_weather_fit"], np.nan)
    ratio = ratio.where(work["solar_power_w_archive_model"] > 20.0, np.nan)
    ratio = ratio.where(work["solar_power_w_obs_smooth"] > 5.0, np.nan)
    ratio = ratio.rolling(
        window=PV_EFFECTIVE_RATIO_WINDOW,
        center=True,
        min_periods=max(3, PV_EFFECTIVE_RATIO_WINDOW // 12),
    ).median()
    # Keep excluded intervals missing until interpolation.  The former generic
    # smoother bfilled an entire long fault from the next valid point, creating
    # nonphysical GHI and a hidden future-data leak.
    ratio = ratio.where(~work["exclude_weather_fit"], np.nan)
    ratio = ratio.interpolate(limit_direction="both").fillna(1.0)
    ratio = clip_series(ratio, 0.0, 1.8)
    work["solar_ratio"] = ratio
    work["GHI_effective"] = work["GHI_archive"] * work["solar_ratio"]
    work["Tcell_effective_C"] = work["Tamb_archive_C"] + PV_TCELL_SEED_GAIN * work["GHI_effective"]
    work["GHI_pv_nowcast"] = work["GHI_effective"]
    work["Tcell_pv_nowcast_C"] = work["Tcell_effective_C"]
    pv_model_eff = []
    for row in work.itertuples(index=False):
        pv_model_eff.append(float(base_model.pv_power_mppt(float(row.GHI_effective), float(row.Tcell_effective_C))))
    work["solar_power_w_nowcast_model"] = np.asarray(pv_model_eff, dtype=float)
    work["solar_power_w_model"] = work["solar_power_w_archive_model"]
    return work


def metrics_from_replay(replay_df: pd.DataFrame) -> Dict[str, float]:
    power_mask = ~replay_df["exclude_power_fit"]
    volt_mask = ~replay_df["exclude_voltage_fit"]
    rp = replay_df.loc[power_mask, "battery_power_w_obs"] - replay_df.loc[power_mask, "battery_power_w_pred"]
    rv = replay_df.loc[volt_mask, "battery_voltage_v_obs"] - replay_df.loc[volt_mask, "battery_voltage_v_pred"]
    all_rp = replay_df["battery_power_w_obs"] - replay_df["battery_power_w_pred"]
    all_rv = replay_df["battery_voltage_v_obs"] - replay_df["battery_voltage_v_pred"]
    metrics = {
        "power_rmse_clean_w": float(np.sqrt(np.mean(rp ** 2))),
        "power_mae_clean_w": float(np.mean(np.abs(rp))),
        "power_rmse_all_w": float(np.sqrt(np.mean(all_rp ** 2))),
        "voltage_rmse_clean_v": float(np.sqrt(np.mean(rv ** 2))),
        "voltage_mae_clean_v": float(np.mean(np.abs(rv))),
        "voltage_rmse_all_v": float(np.sqrt(np.mean(all_rv ** 2))),
        "final_soc_pred": float(replay_df["soc_pred"].iloc[-1]),
        "final_distance_km": float(replay_df["s_km"].iloc[-1]),
    }
    work = replay_df.copy()
    work = work.set_index(pd.to_datetime(work["time_utc"], format="mixed", utc=True))
    fit_scale = (
        work.resample(f"{FIT_RESAMPLE_SEC}s")
        .agg(
            {
                "battery_power_w_obs": "median",
                "battery_power_w_pred": "median",
                "battery_voltage_v_obs": "median",
                "battery_voltage_v_pred": "median",
                "exclude_power_fit": "max",
                "exclude_voltage_fit": "max",
            }
        )
        .dropna()
    )
    if not fit_scale.empty:
        fit_scale["exclude_power_fit"] = fit_scale["exclude_power_fit"].fillna(False).astype(bool)
        fit_scale["exclude_voltage_fit"] = fit_scale["exclude_voltage_fit"].fillna(False).astype(bool)
        power_mask_fit = ~fit_scale["exclude_power_fit"]
        volt_mask_fit = ~fit_scale["exclude_voltage_fit"]
        rp_fit = fit_scale.loc[power_mask_fit, "battery_power_w_obs"] - fit_scale.loc[power_mask_fit, "battery_power_w_pred"]
        rv_fit = fit_scale.loc[volt_mask_fit, "battery_voltage_v_obs"] - fit_scale.loc[volt_mask_fit, "battery_voltage_v_pred"]
        metrics["power_rmse_fit_window_w"] = float(np.sqrt(np.mean(rp_fit ** 2)))
        metrics["power_mae_fit_window_w"] = float(np.mean(np.abs(rp_fit)))
        metrics["voltage_rmse_fit_window_v"] = float(np.sqrt(np.mean(rv_fit ** 2)))

    clean = replay_df.loc[power_mask].copy()
    clean["time_utc"] = pd.to_datetime(clean["time_utc"], format="mixed", utc=True)
    clean["power_residual_w"] = (
        pd.to_numeric(clean["battery_power_w_obs"], errors="coerce")
        - pd.to_numeric(clean["battery_power_w_pred"], errors="coerce")
    )
    timed = clean.dropna(subset=["time_utc", "power_residual_w"]).set_index("time_utc").sort_index()
    for window_sec in (60, 120, 300, 600):
        averaged = timed["power_residual_w"].rolling(
            f"{window_sec}s", min_periods=max(2, window_sec // 20)
        ).mean()
        averaged = averaged[np.isfinite(averaged)]
        metrics[f"power_residual_mean_{window_sec}s_rmse_w"] = (
            float(np.sqrt(np.mean(np.square(averaged)))) if len(averaged) else float("nan")
        )

    if "speed_kmh" in clean.columns and "solar_power_w_obs" in clean.columns and "solar_power_w_model" in clean.columns:
        pv_valid = (
            (pd.to_numeric(clean["speed_kmh"], errors="coerce") >= 12.0)
            & np.isfinite(pd.to_numeric(clean["solar_power_w_obs"], errors="coerce"))
            & np.isfinite(pd.to_numeric(clean["solar_power_w_model"], errors="coerce"))
        )
        if "exclude_weather_fit" in clean.columns:
            pv_valid &= ~clean["exclude_weather_fit"].fillna(False).astype(bool)
        pv_resid = (
            pd.to_numeric(clean.loc[pv_valid, "solar_power_w_obs"], errors="coerce")
            - pd.to_numeric(clean.loc[pv_valid, "solar_power_w_model"], errors="coerce")
        )
        metrics["moving_pv_rmse_w"] = (
            float(np.sqrt(np.mean(np.square(pv_resid)))) if len(pv_resid) else float("nan")
        )
        metrics["moving_pv_sample_count"] = int(len(pv_resid))
        if "panel_deployed_model" in clean.columns:
            deployed_valid = (
                clean["panel_deployed_model"].fillna(False).astype(bool)
                & np.isfinite(pd.to_numeric(clean["solar_power_w_obs"], errors="coerce"))
                & np.isfinite(pd.to_numeric(clean["solar_power_w_model"], errors="coerce"))
            )
            if "exclude_weather_fit" in clean.columns:
                deployed_valid &= ~clean["exclude_weather_fit"].fillna(False).astype(bool)
            deployed_resid = (
                pd.to_numeric(clean.loc[deployed_valid, "solar_power_w_obs"], errors="coerce")
                - pd.to_numeric(clean.loc[deployed_valid, "solar_power_w_model"], errors="coerce")
            )
            metrics["deployed_stop_pv_rmse_w"] = (
                float(np.sqrt(np.mean(np.square(deployed_resid))))
                if len(deployed_resid)
                else float("nan")
            )
            metrics["deployed_stop_pv_sample_count"] = int(len(deployed_resid))

    energy_work = clean.dropna(subset=["s_km", "power_residual_w"]).copy()
    if len(energy_work) >= 2:
        energy_work = energy_work.sort_values("time_utc")
        t = pd.to_datetime(energy_work["time_utc"], format="mixed", utc=True)
        dt_sec = t.diff().dt.total_seconds().to_numpy(dtype=float)
        finite_dt = dt_sec[np.isfinite(dt_sec) & (dt_sec > 0.0) & (dt_sec <= 300.0)]
        fallback_dt = float(np.median(finite_dt)) if finite_dt.size else 5.0
        dt_sec = np.where(np.isfinite(dt_sec) & (dt_sec > 0.0) & (dt_sec <= 300.0), dt_sec, fallback_dt)
        progress = np.maximum.accumulate(pd.to_numeric(energy_work["s_km"], errors="coerce").to_numpy(dtype=float))
        residual = energy_work["power_residual_w"].to_numpy(dtype=float)
        cumulative_error_wh = np.cumsum(residual * dt_sec / 3600.0)
        unique_progress, reverse_index = np.unique(progress[::-1], return_index=True)
        last_index = len(progress) - 1 - reverse_index
        unique_energy = cumulative_error_wh[last_index]
        for window_km in (1.0, 5.0, 10.0, 25.0):
            valid_window = progress >= unique_progress[0] + window_km
            if not np.any(valid_window) or len(unique_progress) < 2:
                metrics[f"energy_error_{window_km:g}km_rmse_wh"] = float("nan")
                continue
            start_energy = np.interp(
                progress[valid_window] - window_km,
                unique_progress,
                unique_energy,
            )
            window_error = cumulative_error_wh[valid_window] - start_energy
            metrics[f"energy_error_{window_km:g}km_rmse_wh"] = float(
                np.sqrt(np.mean(np.square(window_error)))
            )
            metrics[f"energy_error_{window_km:g}km_bias_wh"] = float(np.mean(window_error))
    return metrics


def quick_metrics_from_replay_payload(log_df: pd.DataFrame, replay_payload: Dict[str, np.ndarray]) -> Dict[str, float]:
    power_mask = ~log_df["exclude_power_fit"].to_numpy(dtype=bool)
    volt_mask = ~log_df["exclude_voltage_fit"].to_numpy(dtype=bool)
    power_obs = np.asarray(replay_payload["battery_power_w_obs"], dtype=float)
    power_pred = np.asarray(replay_payload["battery_power_w_pred"], dtype=float)
    volt_obs = np.asarray(replay_payload["battery_voltage_v_obs"], dtype=float)
    volt_pred = np.asarray(replay_payload["battery_voltage_v_pred"], dtype=float)
    soc_pred = np.asarray(replay_payload["soc_pred"], dtype=float)
    rp = power_obs[power_mask] - power_pred[power_mask]
    rv = volt_obs[volt_mask] - volt_pred[volt_mask]
    all_rp = power_obs - power_pred
    all_rv = volt_obs - volt_pred
    return {
        "power_rmse_clean_w": float(np.sqrt(np.mean(rp ** 2))),
        "power_mae_clean_w": float(np.mean(np.abs(rp))),
        "power_rmse_all_w": float(np.sqrt(np.mean(all_rp ** 2))),
        "voltage_rmse_clean_v": float(np.sqrt(np.mean(rv ** 2))),
        "voltage_mae_clean_v": float(np.mean(np.abs(rv))),
        "voltage_rmse_all_v": float(np.sqrt(np.mean(all_rv ** 2))),
        "final_soc_pred": float(soc_pred[-1]),
        "final_distance_km": float(pd.to_numeric(log_df["s_km"], errors="coerce").iloc[-1]),
    }


def retire_anchor_metrics(
    replay_df: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    batt: BatteryFitResult,
) -> Dict[str, float]:
    valid = (
        np.isfinite(replay_df["battery_voltage_v_obs"])
        & np.isfinite(replay_df["battery_current_a_obs"])
        & np.isfinite(replay_df["Tamb_C"])
        & np.isfinite(replay_df["s_km"])
        & (replay_df["battery_voltage_v_obs"] >= INVALID_PACK_VOLTAGE_MIN_V)
    )
    window = replay_df.loc[valid & (replay_df["s_km"] >= ACTUAL_RACE_END_KM - 1.0)].copy()
    if window.empty:
        window = replay_df.loc[valid].tail(6).copy()
    else:
        window = window.tail(min(6, len(window))).copy()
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
    soc_pred = window["soc_pred"].to_numpy(dtype=float)
    v_pred = window["battery_voltage_v_pred"].to_numpy(dtype=float)
    return {
        "retire_anchor_s_km": float(window["s_km"].median()),
        "retire_anchor_voltage_obs_v": float(window["battery_voltage_v_obs"].median()),
        "retire_anchor_voltage_pred_v": float(np.nanmedian(v_pred)),
        "retire_anchor_current_obs_a": float(window["battery_current_a_obs"].median()),
        "retire_anchor_soc_obs": float(np.nanmedian(np.asarray(soc_obs, dtype=float))),
        "retire_anchor_soc_pred": float(np.nanmedian(soc_pred)),
        "retire_anchor_soc_error": float(np.nanmedian(soc_pred) - np.nanmedian(np.asarray(soc_obs, dtype=float))),
    }


def quick_retire_anchor_metrics_from_payload(
    log_df: pd.DataFrame,
    replay_payload: Dict[str, np.ndarray],
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    batt: BatteryFitResult,
    *,
    anchor_km: float = ACTUAL_RACE_END_KM,
) -> Dict[str, float]:
    s_vals = pd.to_numeric(log_df["s_km"], errors="coerce").to_numpy(dtype=float)
    v_obs = np.asarray(replay_payload["battery_voltage_v_obs"], dtype=float)
    v_pred = np.asarray(replay_payload["battery_voltage_v_pred"], dtype=float)
    i_obs = pd.to_numeric(log_df["battery_current_a"], errors="coerce").to_numpy(dtype=float)
    t_obs = pd.to_numeric(log_df["Tamb_archive_C"], errors="coerce").to_numpy(dtype=float)
    soc_pred = np.asarray(replay_payload["soc_pred"], dtype=float)
    valid = (
        np.isfinite(v_obs)
        & np.isfinite(i_obs)
        & np.isfinite(t_obs)
        & np.isfinite(s_vals)
        & (v_obs >= INVALID_PACK_VOLTAGE_MIN_V)
    )
    window_mask = valid & (s_vals >= float(anchor_km) - 1.0)
    idx = np.flatnonzero(window_mask)
    if idx.size == 0:
        idx = np.flatnonzero(valid)[-6:]
    else:
        idx = idx[-min(6, idx.size) :]
    soc_obs = [
        infer_soc_from_loaded_state(
            float(v_obs[k]),
            float(i_obs[k]),
            float(t_obs[k]),
            ocv_df,
            base_model,
            rint_scale=float(batt.rint_scale),
            r_line_ohm=float(batt.r_line_ohm),
        )
        for k in idx
    ]
    return {
        "retire_anchor_s_km": float(np.nanmedian(s_vals[idx])),
        "retire_anchor_voltage_obs_v": float(np.nanmedian(v_obs[idx])),
        "retire_anchor_voltage_pred_v": float(np.nanmedian(v_pred[idx])),
        "retire_anchor_current_obs_a": float(np.nanmedian(i_obs[idx])),
        "retire_anchor_soc_obs": float(np.nanmedian(np.asarray(soc_obs, dtype=float))),
        "retire_anchor_soc_pred": float(np.nanmedian(soc_pred[idx])),
        "retire_anchor_soc_error": float(np.nanmedian(soc_pred[idx]) - np.nanmedian(np.asarray(soc_obs, dtype=float))),
    }


def copy_pv_fit(src: PvFitResult, *, panel_gain: float | None = None, tcell_gain_c_per_wm2: float | None = None) -> PvFitResult:
    return PvFitResult(
        panel_gain=float(src.panel_gain if panel_gain is None else panel_gain),
        tcell_gain_c_per_wm2=float(src.tcell_gain_c_per_wm2 if tcell_gain_c_per_wm2 is None else tcell_gain_c_per_wm2),
        objective=float(src.objective),
        solar_rmse_w=float(src.solar_rmse_w),
        irradiance_source=str(src.irradiance_source),
        operating_state=str(src.operating_state),
        sample_count=int(src.sample_count),
        stop_tilt_fraction=float(src.stop_tilt_fraction),
        stop_solar_rmse_w=float(src.stop_solar_rmse_w),
        stop_sample_count=int(src.stop_sample_count),
    )


def copy_battery_fit(
    src: BatteryFitResult,
    *,
    soc0: float | None = None,
    e_nom_wh: float | None = None,
    rint_scale: float | None = None,
    r_line_ohm: float | None = None,
    eta_charge: float | None = None,
) -> BatteryFitResult:
    return BatteryFitResult(
        soc0=float(src.soc0 if soc0 is None else soc0),
        e_nom_wh=float(src.e_nom_wh if e_nom_wh is None else e_nom_wh),
        rint_scale=float(src.rint_scale if rint_scale is None else rint_scale),
        r_line_ohm=float(src.r_line_ohm if r_line_ohm is None else r_line_ohm),
        eta_charge=float(src.eta_charge if eta_charge is None else eta_charge),
        objective=float(src.objective),
        voltage_rmse_v=float(src.voltage_rmse_v),
    )


def copy_motion_fit(
    src: MotionFitResult,
    *,
    cda: float | None = None,
    crr: float | None = None,
    p_aux_w: float | None = None,
    grade_scale: float | None = None,
    drive_eff_scale: float | None = None,
    headwind_gain: float | None = None,
    regen_utilization: float | None = None,
) -> MotionFitResult:
    return MotionFitResult(
        cda=float(src.cda if cda is None else cda),
        crr=float(src.crr if crr is None else crr),
        p_aux_w=float(src.p_aux_w if p_aux_w is None else p_aux_w),
        grade_scale=float(src.grade_scale if grade_scale is None else grade_scale),
        drive_eff_scale=float(src.drive_eff_scale if drive_eff_scale is None else drive_eff_scale),
        headwind_gain=float(src.headwind_gain if headwind_gain is None else headwind_gain),
        objective=float(src.objective),
        power_rmse_w=float(src.power_rmse_w),
        residual_sigma_w=float(src.residual_sigma_w),
        regen_utilization=float(src.regen_utilization if regen_utilization is None else regen_utilization),
        regen_sample_count=int(src.regen_sample_count),
        regen_fit_rmse_w=float(src.regen_fit_rmse_w),
    )


def replay_metrics_for_candidate(
    base_logs: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
) -> Dict[str, float]:
    work = attach_archive_pv_model(base_logs, base_model, pv)
    work["headwind_effective_ms"] = work["headwind_archive_ms"] * float(mot.headwind_gain)
    replay_payload = joint_replay_core(work, ocv_df, base_model, batt, mot, return_dataframe=False)
    metrics = quick_metrics_from_replay_payload(work, replay_payload)
    metrics.update(quick_retire_anchor_metrics_from_payload(work, replay_payload, ocv_df, base_model, batt))
    return metrics


def post_refine_replay_scalars(
    base_logs: pd.DataFrame,
    ocv_df: pd.DataFrame,
    base_model: SolarCarModel,
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    baseline_metrics: Dict[str, float],
) -> Tuple[PvFitResult, BatteryFitResult, MotionFitResult, Dict[str, float], pd.DataFrame, pd.DataFrame, PostRefineResult]:
    soc0_hi = soc_fit_upper_bound(base_model)
    rng = np.random.default_rng(POST_REFINE_SEED)
    baseline_power = max(float(baseline_metrics.get("power_rmse_clean_w", 1.0)), 60.0)
    baseline_voltage = max(float(baseline_metrics.get("voltage_rmse_clean_v", 1.0)), 1.0)
    baseline_soc_err = max(abs(float(baseline_metrics.get("retire_anchor_soc_error", 0.0))), 0.02)
    baseline_v_anchor = max(
        abs(
            float(baseline_metrics.get("retire_anchor_voltage_pred_v", 0.0))
            - float(baseline_metrics.get("retire_anchor_voltage_obs_v", 0.0))
        ),
        0.5,
    )
    log_sigmas = np.asarray([0.05, 0.05, 0.12, 0.05, 0.20, 0.05, 0.12], dtype=float)
    bounds = [
        (math.log(0.90), math.log(1.08)),
        (math.log(0.92), math.log(1.12)),
        (math.log(0.80), math.log(1.25)),
        (math.log(0.92), math.log(1.08)),
        (math.log(0.75), math.log(1.35)),
        (math.log(0.90), math.log(1.06)),
        (math.log(0.85), math.log(1.30)),
    ]
    if bool(base_model.p.rint_includes_series_path):
        bounds[-1] = (0.0, 0.0)
    target_soc = float(baseline_metrics.get("retire_anchor_soc_obs", baseline_metrics.get("final_soc_pred", batt.soc0)))

    def candidate_from_theta(theta: np.ndarray) -> Tuple[PvFitResult, BatteryFitResult, MotionFitResult]:
        theta = np.asarray(theta, dtype=float)
        scale = np.exp(theta)
        pv_c = copy_pv_fit(
            pv,
            panel_gain=float(np.clip(pv.panel_gain * scale[0], 0.80, 1.25)),
        )
        batt_c = copy_battery_fit(
            batt,
            soc0=float(np.clip(batt.soc0, 0.80, soc0_hi)),
            e_nom_wh=float(
                np.clip(batt.e_nom_wh * scale[5], BATTERY_E_NOM_MIN_WH, BATTERY_E_NOM_MAX_WH)
            ),
            rint_scale=float(
                1.0
                if bool(base_model.p.rint_includes_series_path)
                else np.clip(batt.rint_scale * scale[6], BATTERY_RINT_SCALE_MIN, BATTERY_RINT_SCALE_MAX)
            ),
        )
        mot_c = copy_motion_fit(
            mot,
            cda=float(np.clip(mot.cda * scale[1], 0.07, 0.15)),
            crr=float(np.clip(mot.crr * scale[2], 0.002, 0.02)),
            drive_eff_scale=float(np.clip(mot.drive_eff_scale * scale[3], 0.85, 1.12)),
            headwind_gain=float(np.clip(mot.headwind_gain * scale[4], 0.0, 0.40)),
        )
        return pv_c, batt_c, mot_c

    cache: Dict[Tuple[float, ...], Tuple[PvFitResult, BatteryFitResult, MotionFitResult, Dict[str, float]]] = {}

    def evaluate(theta: np.ndarray):
        key = tuple(np.round(np.asarray(theta, dtype=float), 8))
        if key not in cache:
            pv_c, batt_c, mot_c = candidate_from_theta(np.asarray(theta, dtype=float))
            metrics_c = replay_metrics_for_candidate(base_logs, ocv_df, base_model, pv_c, batt_c, mot_c)
            cache[key] = (pv_c, batt_c, mot_c, metrics_c)
        return cache[key]

    def objective(theta: np.ndarray) -> float:
        _, _, _, metrics_c = evaluate(theta)
        power_term = (float(metrics_c["power_rmse_clean_w"]) / baseline_power) ** 2
        voltage_term = 0.8 * (float(metrics_c["voltage_rmse_clean_v"]) / baseline_voltage) ** 2
        retire_soc_term = 10.0 * (float(metrics_c["retire_anchor_soc_error"]) / TERMINAL_SOC_SIGMA) ** 2
        retire_v_term = 1.8 * (
            (
                float(metrics_c["retire_anchor_voltage_pred_v"]) - float(metrics_c["retire_anchor_voltage_obs_v"])
            )
            / TERMINAL_VOLTAGE_SIGMA_V
        ) ** 2
        final_soc_term = 2.5 * ((float(metrics_c["final_soc_pred"]) - target_soc) / TERMINAL_SOC_SIGMA) ** 2
        retire_improvement_term = 1.5 * (float(metrics_c["retire_anchor_soc_error"]) / baseline_soc_err) ** 2
        retire_voltage_improvement_term = 0.5 * (
            (
                float(metrics_c["retire_anchor_voltage_pred_v"]) - float(metrics_c["retire_anchor_voltage_obs_v"])
            )
            / baseline_v_anchor
        ) ** 2
        prior = 0.10 * float(np.sum((np.asarray(theta, dtype=float) / log_sigmas) ** 2))
        return float(
            power_term
            + voltage_term
            + retire_soc_term
            + retire_v_term
            + final_soc_term
            + retire_improvement_term
            + retire_voltage_improvement_term
            + prior
        )

    zero = np.zeros(7, dtype=float)
    starts = [zero]
    for _ in range(max(0, POST_REFINE_RANDOM_START_COUNT - 1)):
        sample = rng.normal(loc=0.0, scale=0.55 * log_sigmas)
        starts.append(
            clip_to_bounds_vec(
                sample,
                bounds,
            )
        )
    ranked = sorted(((float(objective(start)), start) for start in starts), key=lambda item: item[0])
    best_score, best_theta = ranked[0]
    for _, start in ranked[: max(1, POST_REFINE_LOCAL_TOPK)]:
        res = None
        try:
            res = minimize(
                objective,
                np.asarray(start, dtype=float),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": POST_REFINE_MAXITER},
            )
        except Exception as exc:
            print(
                f"[post-refine] local optimizer failed ({type(exc).__name__}: {exc}); continuing",
                flush=True,
            )
        theta, _ = finite_optimizer_candidate(res, np.asarray(start, dtype=float))
        score = float(objective(theta))
        if score < best_score:
            best_score = score
            best_theta = np.asarray(theta, dtype=float)

    pv_best, batt_best, mot_best, _ = evaluate(best_theta)
    baseline_score = float(objective(zero))
    accepted = bool(best_score + 1.0e-6 < baseline_score)
    if not accepted:
        pv_best, batt_best, mot_best = pv, batt, mot
        best_theta = zero
        best_score = baseline_score

    logs_best = attach_archive_pv_model(base_logs, base_model, pv_best)
    logs_best["headwind_effective_ms"] = logs_best["headwind_archive_ms"] * float(mot_best.headwind_gain)
    replay_best = joint_replay(logs_best, ocv_df, base_model, batt_best, mot_best)
    metrics_best = metrics_from_replay(replay_best)
    metrics_best.update(retire_anchor_metrics(replay_best, ocv_df, base_model, batt_best))

    scales = np.exp(best_theta)
    post = PostRefineResult(
        panel_gain_factor=float(scales[0]),
        cda_factor=float(scales[1]),
        crr_factor=float(scales[2]),
        drive_eff_factor=float(scales[3]),
        headwind_gain_factor=float(scales[4]),
        e_nom_factor=float(scales[5]),
        rint_factor=float(scales[6]),
        objective=float(best_score),
        accepted=accepted,
        power_rmse_clean_w=float(metrics_best["power_rmse_clean_w"]),
        voltage_rmse_clean_v=float(metrics_best["voltage_rmse_clean_v"]),
        retire_anchor_soc_error=float(metrics_best.get("retire_anchor_soc_error", float("nan"))),
        retire_anchor_voltage_error_v=float(
            float(metrics_best.get("retire_anchor_voltage_pred_v", float("nan")))
            - float(metrics_best.get("retire_anchor_voltage_obs_v", float("nan")))
        ),
    )
    return pv_best, batt_best, mot_best, metrics_best, logs_best, replay_best, post


def fit_map_shapes(
    log_df: pd.DataFrame,
    fit_df: pd.DataFrame,
    replay_df: pd.DataFrame,
    base_model: SolarCarModel,
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    ocv_df: pd.DataFrame,
) -> Dict[str, Dict[str, object]]:
    panel_x = np.asarray(base_model.Gg, dtype=float)
    panel_y = np.asarray(base_model.Tcg, dtype=float)
    drive_x = np.asarray(base_model.v_grid, dtype=float)
    drive_y = np.asarray(base_model.tau_grid, dtype=float)
    regen_x = np.asarray(base_model.v_gridR, dtype=float)
    regen_y = np.asarray(base_model.tau_gridR, dtype=float)
    rint_x = np.asarray(base_model.Tg, dtype=float)
    rint_y = np.asarray(base_model.zg, dtype=float)

    pv_work = log_df.copy()
    pv_work["solar_power_w_obs"] = pv_work["solar_power_w_obs"].clip(lower=0.0)
    ghi_col = "GHI_archive"
    pv_agg = {
        "solar_power_w_obs": "median",
        ghi_col: "mean",
        "Tamb_archive_C": "mean",
        "exclude_weather_fit": "max",
    }
    if "speed_kmh" in pv_work.columns:
        pv_agg["speed_kmh"] = "median"
    if "day" in pv_work.columns:
        pv_agg["day"] = "median"
    pv_work = pv_work.set_index(pd.to_datetime(pv_work["time_utc"], format="mixed", utc=True))
    pv_work = (
        pv_work.resample(f"{PV_FIT_RESAMPLE_SEC}s")
        .agg(pv_agg)
        .dropna()
        .reset_index()
    )
    pv_work["exclude_weather_fit"] = pv_work["exclude_weather_fit"].fillna(False).astype(bool)
    pv_y = smooth_series(pv_work["solar_power_w_obs"], window=7).to_numpy(dtype=float)
    pv_ghi = pv_work[ghi_col].to_numpy(dtype=float)
    pv_tcell = pv_work["Tamb_archive_C"].to_numpy(dtype=float) + float(pv.tcell_gain_c_per_wm2) * pv_ghi
    pv_base = np.array([base_pv_power_unlimited(base_model, g, tc) for g, tc in zip(pv_ghi, pv_tcell)], dtype=float)
    pv_target = pv_y / max(float(pv.panel_gain), 1.0e-6)
    pv_mask = (
        (~pv_work["exclude_weather_fit"]).to_numpy(dtype=bool)
        & np.isfinite(pv_y)
        & np.isfinite(pv_ghi)
        & np.isfinite(pv_tcell)
        & np.isfinite(pv_base)
        & (pv_base > 10.0)
        & ((pv_y > 20.0) | (pv_ghi > 80.0))
    )
    if "speed_kmh" in pv_work.columns:
        pv_mask &= pv_work["speed_kmh"].to_numpy(dtype=float) >= 12.0
    pv_limit_w = max(0.0, float(getattr(getattr(base_model, "p", None), "pv_power_limit_w", 0.0)))
    if pv_limit_w > 0.0:
        # Saturated observations identify the installed MPPT ceiling, not the
        # local panel/MPPT efficiency-map curvature below that ceiling.
        pv_mask &= float(pv.panel_gain) * pv_base < 0.98 * pv_limit_w
    pv_groups = independent_map_shape_groups(pv_work)
    combined_pv = fit_separable_shape_with_holdout(
        "panel_mppt_combined",
        panel_x,
        panel_y,
        pv_ghi[pv_mask],
        pv_tcell[pv_mask],
        pv_base[pv_mask],
        pv_target[pv_mask],
        pv_groups[pv_mask],
        MAP_SHAPE_PANEL_RATIO_BOUNDS,
        smooth_weight=0.60,
        anchor_weight=0.35,
    )
    panel_shape = scaled_shape_summary(
        combined_pv,
        MAP_SHAPE_PANEL_MPPT_PANEL_SHARE,
        "panel_eff_map",
    )
    mppt_shape = scaled_shape_summary(
        combined_pv,
        1.0 - MAP_SHAPE_PANEL_MPPT_PANEL_SHARE,
        "mppt_eff_map",
    )
    panel_shape["identifiability_note"] = (
        "Race logs identify the total solar chain more strongly than the panel/MPPT split; "
        "the combined correction is distributed with a strong panel-side preference."
    )
    mppt_shape["identifiability_note"] = panel_shape["identifiability_note"]

    drive_samples_x = []
    drive_samples_y = []
    drive_base = []
    drive_target = []
    drive_groups = []
    regen_samples_x = []
    regen_samples_y = []
    regen_base = []
    regen_target = []
    regen_groups = []
    fit_power = fit_df.loc[
        (~fit_df["exclude_power_fit"])
        & (fit_df["speed_kmh"] >= 12.0)
        & np.isfinite(fit_df["battery_power_w_obs"])
        & np.isfinite(fit_df["solar_power_w_model"])
    ].reset_index(drop=True)
    fit_groups = independent_map_shape_groups(fit_power)
    for sample_index, row in enumerate(fit_power.itertuples(index=False)):
        v_ms = float(row.speed_kmh) / 3.6
        headwind_ms = float(getattr(row, "headwind_effective_ms", getattr(row, "headwind_archive_ms", 0.0)))
        theta = math.atan((float(row.slope_pct) * float(mot.grade_scale)) / 100.0)
        v_rel = max(0.0, v_ms + headwind_ms)
        n_force = base_model.p.m * base_model.p.g * math.cos(theta)
        rho = base_model.air_density(
            float(getattr(row, "Tamb_archive_C", 25.0)),
            float(getattr(row, "alt_m", 0.0)),
        )
        f_aero = 0.5 * rho * float(mot.cda) * (v_rel ** 2)
        f_roll = float(mot.crr) * n_force
        f_grade = base_model.p.m * base_model.p.g * math.sin(theta)
        p_mech = (
            (f_aero + f_roll + f_grade) * v_ms
            + base_model.p.m * float(getattr(row, "accel_ms2", 0.0)) * v_ms
        )
        # Pack plus array power includes auxiliaries. Remove them before
        # inferring a drivetrain efficiency-map target.
        p_dc_obs = (
            float(row.battery_power_w_obs)
            + float(row.solar_power_w_model)
            - float(mot.p_aux_w)
        )
        if p_mech >= 100.0 and p_dc_obs >= 40.0:
            t_m, _ = base_model.torque_from_mech(p_mech, v_ms)
            eff_base = float(
                np.clip(
                    unscaled_map_efficiency(base_model, v_ms, t_m)
                    * float(mot.drive_eff_scale),
                    0.55,
                    0.99,
                )
            )
            eff_target = p_mech / max(p_dc_obs * base_model.p.gear_eta * base_model.p.inverter_eta, 1.0e-6)
            if np.isfinite(eff_target) and 0.40 <= eff_target <= 1.05:
                drive_samples_x.append(v_ms)
                drive_samples_y.append(abs(float(t_m)))
                drive_base.append(eff_base)
                drive_target.append(float(np.clip(eff_target, 0.45, 0.99)))
                drive_groups.append(fit_groups[sample_index])
        elif p_mech <= -60.0 and p_dc_obs <= -20.0:
            t_m, _ = base_model.torque_from_mech(abs(p_mech), v_ms)
            eff_base = float(
                np.clip(
                    unscaled_map_efficiency(base_model, v_ms, t_m, regen=True)
                    * float(mot.drive_eff_scale),
                    0.40,
                    0.95,
                )
            )
            eff_target = -p_dc_obs / max(
                float(mot.regen_utilization)
                * abs(p_mech)
                * base_model.p.gear_eta
                * base_model.p.inverter_eta,
                1.0e-6,
            )
            if np.isfinite(eff_target) and 0.20 <= eff_target <= 1.05:
                regen_samples_x.append(v_ms)
                regen_samples_y.append(abs(float(t_m)))
                regen_base.append(eff_base)
                regen_target.append(float(np.clip(eff_target, 0.35, 0.95)))
                regen_groups.append(fit_groups[sample_index])

    drive_shape = fit_separable_shape_with_holdout(
        "drive_eff_map",
        drive_x,
        drive_y,
        np.asarray(drive_samples_x, dtype=float),
        np.asarray(drive_samples_y, dtype=float),
        np.asarray(drive_base, dtype=float),
        np.asarray(drive_target, dtype=float),
        np.asarray(drive_groups, dtype=object),
        MAP_SHAPE_DRIVE_RATIO_BOUNDS,
        smooth_weight=1.20,
        anchor_weight=0.45,
    )
    regen_shape = fit_separable_shape_with_holdout(
        "regen_eff_map",
        regen_x,
        regen_y,
        np.asarray(regen_samples_x, dtype=float),
        np.asarray(regen_samples_y, dtype=float),
        np.asarray(regen_base, dtype=float),
        np.asarray(regen_target, dtype=float),
        np.asarray(regen_groups, dtype=object),
        MAP_SHAPE_REGEN_RATIO_BOUNDS,
        smooth_weight=1.00,
        anchor_weight=0.45,
    )

    ocv_soc = ocv_df["soc"].to_numpy(dtype=float)
    ocv_v_grid = ocv_df["ocv_v"].to_numpy(dtype=float)
    rint_samples_x = []
    rint_samples_y = []
    rint_base = []
    rint_target = []
    rint_groups = []
    replay_groups = independent_map_shape_groups(replay_df)
    for sample_index, row in enumerate(replay_df.itertuples(index=False)):
        if bool(row.exclude_voltage_fit):
            continue
        i_obs = float(getattr(row, "battery_current_a_obs", getattr(row, "battery_current_a", float("nan"))))
        v_obs = float(getattr(row, "battery_voltage_v_obs", getattr(row, "battery_voltage_v", float("nan"))))
        z_obs = float(getattr(row, "soc_pred", float("nan")))
        t_obs = float(getattr(row, "Tamb_C", getattr(row, "Tamb_archive_C", float("nan"))))
        if not (np.isfinite(i_obs) and np.isfinite(v_obs) and np.isfinite(z_obs) and np.isfinite(t_obs)):
            continue
        if abs(i_obs) < 2.5 or v_obs < INVALID_PACK_VOLTAGE_MIN_V:
            continue
        ocv_v = float(np.interp(np.clip(z_obs, ocv_soc.min(), ocv_soc.max()), ocv_soc, ocv_v_grid))
        r_total = (ocv_v - v_obs) / i_obs
        r_obs = max(1.0e-5, float(r_total) - float(batt.r_line_ohm))
        r_base = max(1.0e-5, float(base_model.R_int(t_obs, z_obs)) * float(batt.rint_scale))
        if np.isfinite(r_obs) and 0.001 <= r_obs <= 0.5:
            rint_samples_x.append(t_obs)
            rint_samples_y.append(float(np.clip(z_obs, rint_y.min(), rint_y.max())))
            rint_base.append(r_base)
            rint_target.append(r_obs)
            rint_groups.append(replay_groups[sample_index])
    rint_shape = fit_separable_shape_with_holdout(
        "rint_map",
        rint_x,
        rint_y,
        np.asarray(rint_samples_x, dtype=float),
        np.asarray(rint_samples_y, dtype=float),
        np.asarray(rint_base, dtype=float),
        np.asarray(rint_target, dtype=float),
        np.asarray(rint_groups, dtype=object),
        MAP_SHAPE_RINT_RATIO_BOUNDS,
        smooth_weight=1.60,
        anchor_weight=0.30,
    )
    if bool(base_model.p.rint_includes_series_path):
        rint_shape = identity_shape_summary(
            "rint_map",
            rint_x,
            rint_y,
            reason="independent_pulse_identified_r0_is_locked_against_road_log_warp",
        )
        rint_shape["adopted"] = False
        rint_shape["adoption_reason"] = (
            "Road-log voltage residuals cannot overwrite the independently pulse-identified R0,total surface."
        )
    # DCIR pulse evidence and the grounded product map agree at the reference
    # operating point.  Let race logs identify only the local T/SoC shape; an
    # unconstrained global map gain otherwise absorbs OCV and state-anchor error.
    reference_t_c = 25.0
    reference_soc = 0.50
    if bool(rint_shape.get("adopted", False)):
        reference_log_gain = float(
            shape_log_surface_at(
                rint_x,
                rint_y,
                rint_shape,
                np.asarray([reference_t_c], dtype=float),
                np.asarray([reference_soc], dtype=float),
            )[0]
        )
        rint_shape["global_log_gain_before_reference_normalization"] = float(
            rint_shape.get("global_log_gain", 0.0)
        )
        rint_shape["global_log_gain"] = float(rint_shape.get("global_log_gain", 0.0)) - reference_log_gain
        rint_shape["reference_normalization"] = {
            "temperature_c": reference_t_c,
            "soc": reference_soc,
            "correction": 1.0,
            "basis": "grounded DCIR map and observed local delta-V/delta-I median",
        }
        holdout_group = rint_shape.get("holdout_group")
        holdout_mask = np.asarray(rint_groups, dtype=object) == holdout_group
        holdout_scale = np.exp(
            shape_log_surface_at(
                rint_x,
                rint_y,
                rint_shape,
                np.asarray(rint_samples_x, dtype=float)[holdout_mask],
                np.asarray(rint_samples_y, dtype=float)[holdout_mask],
            )
        )
        holdout_base = np.asarray(rint_base, dtype=float)[holdout_mask]
        holdout_target = np.asarray(rint_target, dtype=float)[holdout_mask]
        holdout_before = float(np.sqrt(np.mean(np.square(holdout_target - holdout_base))))
        holdout_after = float(
            np.sqrt(np.mean(np.square(holdout_target - holdout_base * holdout_scale)))
        )
        holdout_ratio = holdout_after / max(holdout_before, 1.0e-12)
        rint_shape["validation_rmse_before"] = holdout_before
        rint_shape["validation_rmse_after"] = holdout_after
        rint_shape["validation_rmse_ratio"] = holdout_ratio
        if not np.isfinite(holdout_ratio) or holdout_ratio > MAP_SHAPE_HOLDOUT_RMSE_RATIO_MAX:
            candidate_audit = {
                key: rint_shape.get(key)
                for key in (
                    "rmse_before",
                    "rmse_after",
                    "correction_min",
                    "correction_max",
                    "validation_rmse_before",
                    "validation_rmse_after",
                    "validation_rmse_ratio",
                )
            }
            rejected = identity_shape_summary(
                "rint_map", rint_x, rint_y, reason="reference_normalized_holdout_gate_rejected"
            )
            rejected.update(
                {
                    "adopted": False,
                    "adoption_reason": "reference_normalization_failed_last_group_holdout",
                    "holdout_group": holdout_group,
                    "training_sample_count": rint_shape.get("training_sample_count", 0),
                    "validation_sample_count": rint_shape.get("validation_sample_count", 0),
                    "validation_rmse_before": holdout_before,
                    "validation_rmse_after": holdout_after,
                    "validation_rmse_ratio": holdout_ratio,
                    "candidate_fit": candidate_audit,
                }
            )
            rint_shape = rejected
    rint_pred_scale = np.exp(
        shape_log_surface_at(
            rint_x,
            rint_y,
            rint_shape,
            np.asarray(rint_samples_x, dtype=float),
            np.asarray(rint_samples_y, dtype=float),
        )
    )
    if len(rint_pred_scale):
        rint_shape["rmse_after_reference_normalization"] = float(
            np.sqrt(
                np.mean(
                    (
                        np.asarray(rint_target, dtype=float)
                        - np.asarray(rint_base, dtype=float) * rint_pred_scale
                    )
                    ** 2
                )
            )
        )
    rint_row = np.asarray(rint_shape.get("row_offsets", []), dtype=float)
    rint_col = np.asarray(rint_shape.get("col_offsets", []), dtype=float)
    if len(rint_row) and len(rint_col):
        rint_grid_scale = np.exp(
            float(rint_shape["global_log_gain"]) + rint_row[:, None] + rint_col[None, :]
        )
        rint_shape["correction_min"] = float(np.min(rint_grid_scale))
        rint_shape["correction_max"] = float(np.max(rint_grid_scale))
    ocv_shape = fit_ocv_offset_summary(replay_df, ocv_df)
    ocv_shape["adopted"] = False
    ocv_shape["adoption_reason"] = (
        "Race-log SoC is inferred through the same OCV curve, so an OCV update "
        "would be circular without an independent coulomb-counter or rested pulse-test SoC reference."
    )
    return {
        "panel_mppt_combined": combined_pv,
        "panel_eff_map": panel_shape,
        "mppt_eff_map": mppt_shape,
        "drive_eff_map": drive_shape,
        "regen_eff_map": regen_shape,
        "rint_map": rint_shape,
        "ocv_soc_map": ocv_shape,
    }


def project_rint_map_shape_constraints(
    rint_df: pd.DataFrame,
    *,
    high_soc_from: float | None = None,
    enforce_temperature_nonincreasing: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Return the least-change positive R0 map under optional diagnostic rules.

    Neither high-SoC nor temperature monotonicity is a universal lithium-ion
    law.  Both constraints therefore default off and must never be used to
    certify an independently pulse-identified map.  The optional projection is
    retained only for reproducible counterfactual diagnostics of legacy maps.
    """
    source = rint_df.copy()
    source.index = pd.to_numeric(source.index, errors="raise")
    source.columns = pd.to_numeric(source.columns, errors="raise")
    source = source.sort_index().sort_index(axis=1)
    values = source.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("Rint map must contain finite positive resistance values")

    temperatures = source.index.to_numpy(dtype=float)
    soc = source.columns.to_numpy(dtype=float)
    row_count, col_count = values.shape
    if row_count < 1 or col_count < 2:
        raise ValueError("Rint map needs at least one temperature and two SoC points")

    constraint_rows: List[np.ndarray] = []
    start_col = None
    if high_soc_from is not None:
        first_above = int(np.searchsorted(soc, float(high_soc_from), side="right"))
        start_col = max(0, min(first_above - 1, col_count - 2))
        for row in range(row_count):
            for col in range(start_col, col_count - 1):
                # log(R[row, col + 1]) - log(R[row, col]) <= 0
                constraint = np.zeros(row_count * col_count, dtype=float)
                constraint[row * col_count + col] = -1.0
                constraint[row * col_count + col + 1] = 1.0
                constraint_rows.append(constraint)
    if enforce_temperature_nonincreasing and row_count > 1:
        for row in range(row_count - 1):
            for col in range(col_count):
                # Higher temperature may not increase resistance.
                constraint = np.zeros(row_count * col_count, dtype=float)
                constraint[row * col_count + col] = -1.0
                constraint[(row + 1) * col_count + col] = 1.0
                constraint_rows.append(constraint)

    original_log = np.log(values).reshape(-1)
    if constraint_rows:
        matrix = np.vstack(constraint_rows)
        result = minimize(
            lambda candidate: 0.5 * float(np.sum((candidate - original_log) ** 2)),
            original_log,
            jac=lambda candidate: candidate - original_log,
            constraints={"type": "ineq", "fun": lambda candidate: -(matrix @ candidate)},
            method="SLSQP",
            options={"maxiter": 2000, "ftol": 1.0e-12},
        )
        candidate = np.asarray(result.x, dtype=float)
        max_violation = float(max(0.0, np.max(matrix @ candidate)))
        if not bool(result.success) or max_violation > 1.0e-8:
            raise RuntimeError(
                "Rint physical-shape projection failed: "
                f"success={result.success} violation={max_violation:.3e} "
                f"message={result.message}"
            )
    else:
        result = None
        candidate = original_log.copy()
        max_violation = 0.0

    projected_values = np.exp(candidate.reshape(values.shape))
    projected = pd.DataFrame(projected_values, index=temperatures, columns=soc)
    ratio = projected_values / values
    changed = np.abs(projected_values - values) > 1.0e-12
    report = {
        "method": "unique convex least-squares projection in log-resistance space",
        "high_soc_nonincreasing_from": (
            None if high_soc_from is None else float(high_soc_from)
        ),
        "high_soc_constraint_start_grid_soc": (
            None if start_col is None else float(soc[start_col])
        ),
        "temperature_nonincreasing": bool(enforce_temperature_nonincreasing),
        "constraint_count": int(len(constraint_rows)),
        "changed_cell_count": int(np.count_nonzero(changed)),
        "total_cell_count": int(values.size),
        "correction_ratio_min": float(np.min(ratio)),
        "correction_ratio_max": float(np.max(ratio)),
        "log_rmse_change": float(np.sqrt(np.mean((candidate - original_log) ** 2))),
        "max_constraint_violation": max_violation,
        "optimizer_success": bool(result is None or result.success),
        "optimizer_message": "no constraints" if result is None else str(result.message),
        "interpretation": (
            "directional constraints are diagnostic hypotheses, not universal physics; "
            "release requires independent rested multi-current pulse evidence and uses "
            "no directional projection"
        ),
    }
    return projected, report


def write_scaled_maps(
    source_map_assets: Dict[str, Path],
    out_maps_dir: Path,
    *,
    shape_fits: Dict[str, Dict[str, object]] | None = None,
) -> Dict[str, Path]:
    ensure_dir(out_maps_dir)
    path_map = {}
    shape_fits = shape_fits or {}
    for key in ("drive_eff_map", "drive_map_eco", "drive_map_power", "regen_eff_map", "regen_map_eco", "regen_map_power", "panel_eff_map", "mppt_eff_map"):
        src = Path(source_map_assets[key]).resolve()
        dst = out_maps_dir / src.name
        df = pd.read_csv(src, index_col=0)
        if "drive" in key:
            scaled = apply_shape_summary_to_df(
                df.clip(lower=0.45, upper=0.99),
                shape_fits.get("drive_eff_map", identity_shape_summary(key, df.index.to_numpy(dtype=float), df.columns.to_numpy(dtype=float))),
                lower=0.45,
                upper=0.99,
            )
            scaled.to_csv(dst)
        elif "regen" in key:
            scaled = apply_shape_summary_to_df(
                df.clip(lower=0.40, upper=0.95),
                shape_fits.get("regen_eff_map", identity_shape_summary(key, df.index.to_numpy(dtype=float), df.columns.to_numpy(dtype=float))),
                lower=0.40,
                upper=0.95,
            )
            scaled.to_csv(dst)
        elif key == "panel_eff_map":
            scaled = apply_shape_summary_to_df(
                df.clip(lower=0.0, upper=0.40),
                shape_fits.get("panel_eff_map", identity_shape_summary(key, df.index.to_numpy(dtype=float), df.columns.to_numpy(dtype=float))),
                lower=0.0,
                upper=0.40,
            )
            scaled.to_csv(dst)
        elif key == "mppt_eff_map":
            scaled = apply_shape_summary_to_df(
                df.clip(lower=0.60, upper=0.995),
                shape_fits.get("mppt_eff_map", identity_shape_summary(key, df.index.to_numpy(dtype=float), df.columns.to_numpy(dtype=float))),
                lower=0.60,
                upper=0.995,
            )
            scaled.to_csv(dst)
        else:
            df.to_csv(dst)
        path_map[key] = dst
    rint_src = Path(source_map_assets["rint_map"]).resolve()
    rint_dst = out_maps_dir / rint_src.name.replace("Rint_T_by_soc", "Rint_T_by_soc_fitted")
    rint_df = pd.read_csv(rint_src, index_col=0)
    rint_scaled = apply_shape_summary_to_df(
        rint_df.clip(lower=1.0e-5, upper=1.0),
        shape_fits.get("rint_map", identity_shape_summary("rint_map", rint_df.index.to_numpy(dtype=float), rint_df.columns.to_numpy(dtype=float))),
        lower=1.0e-5,
        upper=1.0,
    )
    # Preserve the shape identified by independent pulses.  A forced high-SoC
    # or temperature direction would erase chemistry-specific behaviour and can
    # turn a valid U-shaped R0 surface into a false monotone one.
    rint_scaled, shape_projection = project_rint_map_shape_constraints(rint_scaled)
    rint_scaled.to_csv(rint_dst)
    if "rint_map" in shape_fits:
        shape_fits["rint_map"]["physical_shape_projection"] = shape_projection
    path_map["rint_map"] = rint_dst
    if "ocv_soc_map" in source_map_assets:
        ocv_src = Path(source_map_assets["ocv_soc_map"]).resolve()
        ocv_dst = out_maps_dir / ocv_src.name
        ocv_source_df = pd.read_csv(ocv_src)
        ocv_shape = shape_fits.get("ocv_soc_map", {})
        if bool(ocv_shape.get("adopted", False)):
            ocv_source_df = apply_ocv_offset_summary(ocv_source_df, ocv_shape)
        ocv_source_df.to_csv(ocv_dst, index=False)
        path_map["ocv_soc_map"] = ocv_dst
    for key in ("r1_map", "tau_map"):
        if key in source_map_assets:
            source = Path(source_map_assets[key]).resolve()
            destination = out_maps_dir / source.name
            pd.read_csv(source, index_col=0).to_csv(destination)
            path_map[key] = destination
    return path_map


def planning_race_km_from_route(route_profile: pd.DataFrame) -> float:
    public_info = SRC_PACKAGE / "data" / "public" / "bwsc2025_public_info.yaml"
    if public_info.exists():
        try:
            with public_info.open("r", encoding="utf-8") as f:
                payload = yaml.safe_load(f) or {}
            event = payload.get("event", {}) if isinstance(payload, dict) else {}
            route_finish_ref = float(event.get("route_finish_ref_km", 0.0) or 0.0)
            if route_finish_ref > 0.0:
                return route_finish_ref
        except Exception:
            pass
    if "dist_km" in route_profile.columns:
        dist_vals = pd.to_numeric(route_profile["dist_km"], errors="coerce").dropna()
        if not dist_vals.empty:
            return float(dist_vals.max())
    return OFFICIAL_CLASSIFIED_DISTANCE_KM


def write_route_assets(
    route_profile: pd.DataFrame,
    route_waypoints: pd.DataFrame,
    out_dir: Path,
    *,
    planning_race_km: float,
) -> Dict[str, Path]:
    ensure_dir(out_dir)
    route_profile_path = out_dir / f"{PACKAGE_NAME}_route_profile.csv"
    route_waypoints_path = out_dir / f"{PACKAGE_NAME}_route_waypoints.csv"
    speed_profile_path = out_dir / f"{PACKAGE_NAME}_speed_profile.csv"
    route_profile.to_csv(route_profile_path, index=False)
    route_waypoints.to_csv(route_waypoints_path, index=False)
    pd.DataFrame({"dist_km": [0.0, float(planning_race_km)], "v_max_kmh": [110.0, 110.0]}).to_csv(
        speed_profile_path,
        index=False,
    )
    return {
        "route_profile_csv": route_profile_path,
        "route_waypoints_csv": route_waypoints_path,
        "speed_profile_csv": speed_profile_path,
    }


def drive_windows_from_anchors() -> List[Tuple[datetime, datetime, str]]:
    items = [
        ("2025-08-24T08:21:00", "2025-08-24T17:09:00", "Day1 drive"),
        ("2025-08-25T08:09:00", "2025-08-25T17:05:00", "Day2 drive"),
        ("2025-08-26T08:05:00", "2025-08-26T16:57:00", "Day3 drive"),
        ("2025-08-27T08:00:00", "2025-08-27T16:49:00", "Day4 drive"),
        ("2025-08-28T08:35:00", "2025-08-28T16:59:00", "Day5 drive"),
        ("2025-08-29T08:45:00", "2025-08-29T14:46:00", "Day6 drive"),
    ]
    return [(local_dt(a), local_dt(b), label) for a, b, label in items]


def write_drive_schedule_yaml(out_path: Path) -> None:
    payload = {"deny_by_default": True, "drive_windows": []}
    for start_local, end_local, label in drive_windows_from_anchors():
        payload["drive_windows"].append(
            {
                "label": label,
                "start_utc": iso_z(start_local),
                "end_utc": iso_z(end_local),
                "v_min_kmh": 0.0,
                "v_max_kmh": 110.0,
            }
        )
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def write_stops_yaml(out_path: Path) -> None:
    stops = build_stop_records()
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump({"stops": stops}, f, sort_keys=False, allow_unicode=True)


def write_control_stops_yaml(out_path: Path) -> None:
    stops = []
    seen_s = set()
    for row in build_stop_records():
        if not row["is_control_stop"]:
            continue
        if float(row.get("dwell_sec", 0.0)) < CONTROL_STOP_MIN_DWELL_SEC:
            continue
        s_key = round(float(row.get("s_km", 0.0)), 3)
        if s_key in seen_s:
            continue
        seen_s.add(s_key)
        stops.append(row)
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump({"stops": stops}, f, sort_keys=False, allow_unicode=True)


def ideal_tracking_poa_wm2(
    ghi_wm2: pd.Series | np.ndarray,
    dni_wm2: pd.Series | np.ndarray,
    dhi_wm2: pd.Series | np.ndarray,
    *,
    ground_albedo: float = 0.20,
) -> np.ndarray:
    """Approximate sun-normal POA from independent GHI/DNI/DHI components.

    The direct term is DNI.  The diffuse and ground-reflected terms use the
    isotropic-sky transposition at a tilt equal to solar zenith, recovered from
    BHI / DNI.  This is an upper physical reference for manual stop tilting,
    not an assertion that the team always achieved perfect tracking.
    """
    ghi = np.clip(np.asarray(ghi_wm2, dtype=float), 0.0, None)
    dni = np.clip(np.asarray(dni_wm2, dtype=float), 0.0, None)
    dhi = np.clip(np.asarray(dhi_wm2, dtype=float), 0.0, None)
    cos_zenith = np.divide(
        np.clip(ghi - dhi, 0.0, None),
        dni,
        out=np.zeros_like(ghi),
        where=dni > 1.0,
    )
    cos_zenith = np.clip(cos_zenith, 0.0, 1.0)
    sky = dhi * (1.0 + cos_zenith) * 0.5
    ground = float(ground_albedo) * ghi * (1.0 - cos_zenith) * 0.5
    poa = dni + sky + ground
    return np.where((ghi <= 1.0) & (dni <= 1.0), 0.0, np.maximum(poa, 0.0))


def write_nominal_planning_weather_grid_csv(
    weather_grid_df: pd.DataFrame,
    out_csv: Path,
    pv: PvFitResult,
    mot: MotionFitResult,
) -> Path:
    df = weather_grid_df.copy()
    ghi = pd.to_numeric(df["GHI_archive"], errors="coerce").fillna(0.0)
    dni = (
        pd.to_numeric(df["DNI_archive"], errors="coerce").fillna(0.0)
        if "DNI_archive" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    dhi = (
        pd.to_numeric(df["DHI_archive"], errors="coerce").fillna(0.0)
        if "DHI_archive" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    has_irradiance_components = "DNI_archive" in df.columns and "DHI_archive" in df.columns
    poa_stop_ideal = ideal_tracking_poa_wm2(ghi, dni, dhi) if has_irradiance_components else ghi.to_numpy(dtype=float)
    out = pd.DataFrame(
        {
            "time": pd.to_datetime(df["time_utc"], format="mixed", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "s_km": pd.to_numeric(df["s_km"], errors="coerce"),
            "route_progress_km": pd.to_numeric(df["s_km"], errors="coerce"),
            "lat": pd.to_numeric(df.get("lat"), errors="coerce"),
            "lon": pd.to_numeric(df.get("lon"), errors="coerce"),
            "GHI": ghi,
            "DNI": dni,
            "DHI": dhi,
            "POA_drive": ghi,
            "POA_stop_ideal": poa_stop_ideal,
            "Tamb_C": pd.to_numeric(df["Tamb_archive_C"], errors="coerce"),
            "headwind_ms": pd.to_numeric(df["headwind_archive_ms"], errors="coerce") * float(mot.headwind_gain),
            "wind_dir_deg": pd.to_numeric(df["wind_dir_deg"], errors="coerce"),
            "route_heading_deg": pd.to_numeric(df["route_heading_deg"], errors="coerce"),
        }
    )
    out["Tcell_C"] = pd.to_numeric(out["Tamb_C"], errors="coerce") + float(pv.tcell_gain_c_per_wm2) * pd.to_numeric(
        out["POA_drive"],
        errors="coerce",
    )
    out["Tcell_drive_C"] = out["Tcell_C"]
    out["Tcell_stop_ideal_C"] = pd.to_numeric(out["Tamb_C"], errors="coerce") + float(
        pv.tcell_gain_c_per_wm2
    ) * pd.to_numeric(out["POA_stop_ideal"], errors="coerce")
    out["weather_source"] = "openmeteo_archive_instant_GHI_DNI_DHI_with_physical_POA_transposition"
    out["radiation_temporal_semantics"] = "instant_at_timestamp"
    out["headwind_gain_applied"] = float(mot.headwind_gain)
    out["headwind_semantics"] = "route_relative_archive_wind_scaled_once_by_fitted_exposure_gain"
    out["weather_grid_role"] = "counterfactual_route_time_grid_sample_at_simulated_time_and_distance"
    ensure_dir(out_csv.parent)
    out.sort_values(["time", "s_km"]).to_csv(out_csv, index=False)
    return out_csv


def write_stop_catalog_csv(out_path: Path) -> Path:
    ensure_dir(out_path.parent)
    pd.DataFrame(build_stop_records()).to_csv(out_path, index=False)
    return out_path


def write_observed_weather_csv(log_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    work = log_df.copy()
    work = work.set_index(pd.to_datetime(work["time_utc"], format="mixed", utc=True))
    tcell_model_col = "Tcell_model_C" if "Tcell_model_C" in work.columns else "Tcell_effective_C"
    agg = {
        "GHI_archive": "median",
        "Tamb_archive_C": "median",
        tcell_model_col: "median",
        "headwind_archive_ms": "median",
        "wind_dir_deg": "median",
        "route_heading_deg": "median",
        "s_km": "median",
        "solar_power_w_model": "median",
        "solar_power_w_obs": "median",
    }
    if "GHI_effective" in work.columns:
        agg["GHI_effective"] = "median"
    for optional_col in ("DNI_archive", "DHI_archive", "BHI_archive", "Tcell_pv_nowcast_C"):
        if optional_col in work.columns:
            agg[optional_col] = "median"
    if "headwind_effective_ms" in work.columns:
        agg["headwind_effective_ms"] = "median"
    grouped = work.resample("10min").agg(
        agg
    )
    grouped = grouped.dropna(
        subset=["GHI_archive", "Tamb_archive_C", tcell_model_col, "s_km"]
    ).reset_index()
    ghi_out = grouped["GHI_archive"]
    headwind_out = grouped["headwind_effective_ms"] if "headwind_effective_ms" in grouped.columns else grouped["headwind_archive_ms"]
    out = pd.DataFrame(
        {
            "time": grouped["time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "GHI": ghi_out,
            "Tamb_C": grouped["Tamb_archive_C"],
            "Tcell_C": grouped[tcell_model_col],
            "headwind_ms": headwind_out,
            "wind_dir_deg": grouped["wind_dir_deg"],
            "route_heading_deg": grouped["route_heading_deg"],
            "route_progress_km": grouped["s_km"],
            "solar_power_w_model": grouped["solar_power_w_model"],
            "solar_power_w_obs": grouped["solar_power_w_obs"],
            "GHI_archive": grouped["GHI_archive"],
            "headwind_archive_ms": grouped["headwind_archive_ms"],
            "weather_source": "openmeteo_archive_external_weather_only",
        }
    )
    if "GHI_effective" in grouped.columns:
        out["GHI_pv_nowcast_diagnostic"] = grouped["GHI_effective"]
    if "Tcell_pv_nowcast_C" in grouped.columns:
        out["Tcell_pv_nowcast_C"] = grouped["Tcell_pv_nowcast_C"]
    if "DNI_archive" in grouped.columns and "DHI_archive" in grouped.columns:
        out["DNI"] = grouped["DNI_archive"]
        out["DHI"] = grouped["DHI_archive"]
        out["POA_drive"] = grouped["GHI_archive"]
        out["POA_stop_ideal"] = ideal_tracking_poa_wm2(
            grouped["GHI_archive"], grouped["DNI_archive"], grouped["DHI_archive"]
        )
    ensure_dir(out_csv.parent)
    out.to_csv(out_csv, index=False)
    return out


def write_normalized_logs(log_df: pd.DataFrame, replay_df: pd.DataFrame, package_dir: Path) -> Dict[str, Path]:
    out_dir = package_dir / "data" / "observed"
    ensure_dir(out_dir)
    observed_csv = out_dir / "bwsc2025_observed_log_5s.csv"
    fit_csv = out_dir / f"bwsc2025_fit_dataset_{FIT_RESAMPLE_SEC}s.csv"
    replay_csv = out_dir / "bwsc2025_replay_validation_5s.csv"
    log_df.assign(
        time_utc=log_df["time_utc"].map(iso_z),
        time_local=log_df["time_local"].astype(str),
    ).to_csv(observed_csv, index=False)
    replay_df.assign(
        time_utc=replay_df["time_utc"].map(iso_z),
        time_local=replay_df["time_local"].astype(str),
    ).to_csv(replay_csv, index=False)
    fit_df = resample_for_fit(log_df)
    fit_df.assign(
        time_utc=fit_df["time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        time_local=fit_df["time_local"].astype(str),
    ).to_csv(fit_csv, index=False)
    return {"observed_csv": observed_csv, "fit_csv": fit_csv, "replay_csv": replay_csv}


def write_profile(
    base_cfg: dict,
    package_dir: Path,
    route_assets: Dict[str, Path],
    planning_weather_csv: Path,
    planning_stop_yaml: Path,
    planning_schedule_yaml: Path,
    observed_weather_csv: Path,
    actual_stop_yaml: Path,
    actual_schedule_yaml: Path,
    map_assets: Dict[str, Path],
    ocv_csv: Path,
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    *,
    fixed_mass_kg: float | None = None,
    profile_upper_max_iter: int = DEFAULT_PROFILE_UPPER_MAX_ITER,
    planning_race_km: float,
) -> Path:
    cfg = json.loads(json.dumps(base_cfg))
    cfg.setdefault("meta", {})
    cfg["meta"]["name"] = PACKAGE_NAME
    cfg["meta"]["purpose"] = "BWSC 2025 package fitted against the actual race logs and observed route weather."
    cfg["meta"]["notes"] = [
        "This profile duplicates bwsc2025_public and replaces the route, weather, and model with a log-fitted version.",
        "Observed weather is kept separately for replay/validation, while forecast_csv points to a full-course spatiotemporal planning weather grid.",
        "The planning profile uses full-race daily drive windows and control stops only; actual trouble stops are not injected into nominal optimization.",
        "PV reproduction uses a fitted effective-irradiance reconstruction, a fitted panel scalar gain, and low-dimensional panel/MPPT map shape corrections.",
        "Headwind is attenuated by a fitted exposure gain before it is written to the planning/replay weather CSVs.",
        "Drive, regen, and internal-resistance maps are corrected by smooth separable row/column warps before the final scalar refit pass.",
        "Vehicle mass is fixed to the user-specified value during the motion fit instead of being absorbed into CdA/Crr.",
        "simulation.soc0 is clipped to model.soc_max, live.autocal.aux_power_w_init is synchronized to model.P_aux, and the nominal planner does not mix uncertainty reserve into the base plan.",
    ]
    cfg["paths"]["route_waypoints_csv"] = os.path.relpath(route_assets["route_waypoints_csv"], package_dir).replace("\\", "/")
    cfg["paths"]["route_profile_csv"] = os.path.relpath(route_assets["route_profile_csv"], package_dir).replace("\\", "/")
    cfg["paths"]["speed_profile_csv"] = os.path.relpath(route_assets["speed_profile_csv"], package_dir).replace("\\", "/")
    cfg["paths"]["forecast_csv"] = os.path.relpath(planning_weather_csv, package_dir).replace("\\", "/")
    cfg["paths"]["observed_weather_csv"] = os.path.relpath(observed_weather_csv, package_dir).replace("\\", "/")
    progress_reference_csv = package_dir / "data" / "observed" / "bwsc2025_observed_log_5s.csv"
    if progress_reference_csv.exists():
        cfg["paths"]["progress_reference_csv"] = os.path.relpath(progress_reference_csv, package_dir).replace("\\", "/")
    cfg["paths"]["stop_yaml"] = os.path.relpath(planning_stop_yaml, package_dir).replace("\\", "/")
    cfg["paths"]["drive_schedule_yaml"] = os.path.relpath(planning_schedule_yaml, package_dir).replace("\\", "/")
    cfg["paths"]["actual_stop_yaml"] = os.path.relpath(actual_stop_yaml, package_dir).replace("\\", "/")
    cfg["paths"]["actual_drive_schedule_yaml"] = os.path.relpath(actual_schedule_yaml, package_dir).replace("\\", "/")
    cfg["paths"]["drive_eff_map"] = os.path.relpath(map_assets["drive_eff_map"], package_dir).replace("\\", "/")
    cfg["paths"]["regen_eff_map"] = os.path.relpath(map_assets["regen_eff_map"], package_dir).replace("\\", "/")
    cfg["paths"]["rint_map"] = os.path.relpath(map_assets["rint_map"], package_dir).replace("\\", "/")
    cfg["paths"]["r1_map"] = os.path.relpath(map_assets["r1_map"], package_dir).replace("\\", "/")
    cfg["paths"]["tau_map"] = os.path.relpath(map_assets["tau_map"], package_dir).replace("\\", "/")
    cfg["paths"]["panel_eff_map"] = os.path.relpath(map_assets["panel_eff_map"], package_dir).replace("\\", "/")
    cfg["paths"]["mppt_eff_map"] = os.path.relpath(map_assets["mppt_eff_map"], package_dir).replace("\\", "/")
    cfg["paths"]["drive_map_eco"] = os.path.relpath(map_assets["drive_map_eco"], package_dir).replace("\\", "/")
    cfg["paths"]["drive_map_power"] = os.path.relpath(map_assets["drive_map_power"], package_dir).replace("\\", "/")
    cfg["paths"]["regen_map_eco"] = os.path.relpath(map_assets["regen_map_eco"], package_dir).replace("\\", "/")
    cfg["paths"]["regen_map_power"] = os.path.relpath(map_assets["regen_map_power"], package_dir).replace("\\", "/")
    cfg["paths"]["ocv_soc_map"] = os.path.relpath(ocv_csv, package_dir).replace("\\", "/")
    cfg.setdefault("runtime", {})
    cfg["runtime"]["forecast_time_mode"] = "absolute"
    cfg["runtime"]["forecast_time_tz"] = "Australia/Darwin"
    cfg.setdefault("simulation", {})
    cfg["simulation"]["output_dir"] = f"project_packages/{PACKAGE_NAME}/outputs/prerace"
    cfg["simulation"]["output_prefix"] = PACKAGE_NAME
    cfg["simulation"]["latest_manifest_json"] = f"project_packages/{PACKAGE_NAME}/outputs/prerace/latest_simulation_run.json"
    cfg["simulation"]["start_utc"] = iso_z(RACE_START_LOCAL)
    cfg["simulation"]["forecast_start_time_utc"] = iso_z(RACE_START_LOCAL)
    cfg["simulation"]["start_s_km"] = 0.0
    cfg["simulation"]["Tb0"] = 25.0
    cfg["simulation"]["energy_budget"] = True
    cfg.setdefault("live", {})
    cfg["live"]["forecast_time_mode"] = "absolute"
    cfg["live"]["forecast_time_tz"] = "Australia/Darwin"
    cfg.setdefault("live", {}).setdefault("weather", {})
    cfg.setdefault("live", {}).setdefault("autocal", {})
    cfg["live"]["weather"]["tcell_gain"] = round(float(pv.tcell_gain_c_per_wm2), 5)
    cfg.setdefault("model", {})
    if fixed_mass_kg is not None:
        cfg["model"]["m"] = round(float(fixed_mass_kg), 3)
    cfg["model"]["CdA"] = round(float(mot.cda), 6)
    cfg["model"]["Crr"] = round(float(mot.crr), 6)
    cfg["model"]["P_aux"] = round(float(mot.p_aux_w), 3)
    # The M2096 eta_t map is Pm/Pin for the motor and controller together.
    # Applying another inverter efficiency would count controller loss twice.
    cfg["model"]["inverter_eta"] = 1.0
    cfg["model"]["drive_eff_map_basis"] = "controller_dc_input_to_motor_mechanical_output"
    cfg["model"]["air_density_mode"] = "ideal_gas_altitude"
    cfg["model"].setdefault("air_density_reference_pressure_pa", 101325.0)
    cfg["model"]["panel_gain"] = round(float(pv.panel_gain), 6)
    cfg["model"]["grade_scale"] = round(float(mot.grade_scale), 6)
    cfg["model"]["drive_eff_scale"] = round(float(mot.drive_eff_scale), 6)
    cfg["model"]["regen_eff_scale"] = round(float(mot.drive_eff_scale), 6)
    cfg["model"]["regen_utilization"] = round(float(mot.regen_utilization), 6)
    cfg["model"]["rint_scale"] = 1.0
    cfg["model"]["rint_includes_series_path"] = True
    cfg["model"]["r_line_ohm"] = 0.0
    cfg["model"]["eta_charge"] = round(float(batt.eta_charge), 6)
    cfg["model"]["E_nom_Wh"] = round(float(batt.e_nom_wh), 3)
    cfg["model"]["Q_nom_Ah"] = round(float(batt.e_nom_wh) / BATTERY_NOMINAL_VOLTAGE_V, 6)
    ocv_values = pd.to_numeric(pd.read_csv(ocv_csv)["ocv_v"], errors="coerce").dropna()
    if ocv_values.empty:
        raise ValueError(f"adopted OCV map has no finite ocv_v values: {ocv_csv}")
    ocv_max_v = float(ocv_values.max())
    if ocv_max_v > BATTERY_PACK_MAX_CHARGE_V + 1.0e-6:
        raise ValueError(
            f"adopted OCV maximum {ocv_max_v:.6f} V exceeds the grounded "
            f"25S pack limit {BATTERY_PACK_MAX_CHARGE_V:.6f} V"
        )
    cfg["model"]["V_min"] = round(float(ocv_values.min()), 3)
    cfg["model"]["V_max"] = round(BATTERY_PACK_MAX_CHARGE_V, 3)
    cfg["model"]["soc_min"] = 0.10
    soc_max_cfg = float(cfg["model"].get("soc_max", 0.98))
    cfg["simulation"]["soc0"] = round(float(min(batt.soc0, soc_max_cfg)), 4)
    cfg["live"]["autocal"]["aux_power_w_init"] = round(float(mot.p_aux_w), 3)
    cfg.setdefault("mpc", {})
    cfg["mpc"]["stop_tilt_fraction"] = round(float(np.clip(pv.stop_tilt_fraction, 0.0, 1.0)), 6)
    cfg["mpc"].setdefault("control_stop_tilt_fraction", 0.0)
    cfg["mpc"].setdefault("control_stop_arrival_tolerance_km", 0.2)
    cfg["mpc"].setdefault("control_stop_stationary_speed_kmh", 2.0)
    cfg["mpc"].setdefault("control_stop_brake_decel_kmhps", 3.5)
    cfg["mpc"].setdefault("control_stop_brake_margin_km", 0.03)
    cfg["mpc"]["race_km"] = round(float(planning_race_km), 3)
    cfg["mpc"]["terminal_soc_min"] = 0.10
    cfg["mpc"]["upper_mode"] = "distance"
    cfg["mpc"]["upper_ds_km"] = 10.0
    cfg["mpc"]["upper_horizon_km"] = round(float(planning_race_km), 3)
    cfg["mpc"]["upper_max_steps"] = 24
    cfg["mpc"]["upper_horizon_mode"] = "adaptive_full_race"
    cfg["mpc"]["upper_adaptive_min_ds_km"] = 10.0
    cfg["mpc"]["upper_adaptive_max_ds_km"] = 240.0
    cfg["mpc"]["upper_adaptive_growth"] = 1.18
    cfg["mpc"]["upper_ctrl_km"] = 250.0
    cfg["mpc"]["upper_max_iter"] = int(profile_upper_max_iter)
    cfg["mpc"]["upper_replan_sec"] = 3600.0
    cfg["mpc"]["upper_day_end_soc_min"] = 0.10
    cfg["mpc"]["soc_guard_margin"] = 0.005
    cfg["mpc"]["upper_cost"] = {
        "w_wait": 1.0,
        "w_travel_time": 1.0,
        "w_terminal_soc_min": 30.0,
        "w_day_end_soc_min": 1.0e5,
        "w_soc_day_max": float(cfg["mpc"].get("w_soc_day_max", 1.0e4)),
        "w_soc_day_track": float(cfg["mpc"].get("w_soc_day_track", 0.0)),
        "w_speed_smooth": float(cfg["mpc"].get("w_dv", 40.0)),
        "w_dv_limit": float(cfg["mpc"].get("w_dv_limit", 2.0)),
        "w_speed_limit": float(cfg["mpc"].get("w_speed_limit", 50.0)),
        "w_drive_window": 1.0e5,
        "w_current_sq": float(cfg["mpc"].get("w_current", 0.01)),
        "w_pack_energy": 1.0,
        "w_joule_loss": 4.0,
        "w_aero_energy": 0.8,
        "w_mech_energy": 0.1,
        "w_kinetic_pos": 2.0,
        "w_pack_power_slew": 60.0,
        "w_speed_quartic": 0.03,
        "w_solar_headroom": 0.0,
        "w_temp": float(cfg["mpc"].get("w_T", 5.0)),
        "w_soc_terminal": float(cfg["mpc"].get("w_soc_terminal", 1.0e5)),
        "w_soc_floor_barrier": 0.01,
        "w_uncertainty_reserve": 0.0,
        "speed_quartic_scale_kmh": 80.0,
        "soc_solar_headroom_max": 0.92,
        "solar_headroom_power_scale_w": 1000.0,
        "soc_floor_barrier_eps": 0.01,
        "reserve_soc_per_hour": 0.0,
        "reserve_soc_max_extra": 0.0,
        "constraint_penalty": 1.0e4,
    }
    # Keep the full-race nominal planner free from linear SoC tracking, but
    # give it a physically meaningful terminal reserve target near the floor.
    cfg["mpc"]["soc_finish_target"] = float(
        np.clip(NOMINAL_FINISH_SOC_TARGET, cfg["model"]["soc_min"], float(cfg["model"].get("soc_max", 0.98)))
    )
    cfg["mpc"]["w_soc_progress"] = 0.0
    cfg["mpc"]["w_soc_terminal"] = float(cfg["mpc"]["upper_cost"]["w_soc_terminal"])
    profile_yaml = package_dir / "profile.yaml"
    with profile_yaml.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return profile_yaml


def write_fit_summary_yaml(
    package_dir: Path,
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    metrics: Dict[str, float],
    batt_stage: BatteryFitResult,
    mot_stage: MotionFitResult,
    joint_info: Dict[str, float],
    map_shape_fit: Dict[str, object],
    pre_map_metrics: Dict[str, float],
    *,
    post_refine: PostRefineResult | None = None,
    grounded_map_summary: Dict[str, object] | None = None,
    retire_anchor: Dict[str, float] | None = None,
    fixed_mass_kg: float | None = None,
    profile_upper_max_iter: int = DEFAULT_PROFILE_UPPER_MAX_ITER,
    planning_race_km: float | None = None,
) -> Path:
    out_path = package_dir / "outputs" / "identification" / f"{PACKAGE_NAME}_fit_summary.yaml"
    ensure_dir(out_path.parent)
    payload = {
        "pv_fit": pv.__dict__,
        "stagewise_battery_fit": batt_stage.__dict__,
        "stagewise_motion_fit": mot_stage.__dict__,
        "battery_fit": batt.__dict__,
        "motion_fit": mot.__dict__,
        "joint_fit": joint_info,
        "map_shape_fit": map_shape_fit,
        "pre_map_shape_validation_metrics": pre_map_metrics,
        "post_refine": post_refine.__dict__ if post_refine else {},
        "validation_metrics": metrics,
        "retire_anchor": retire_anchor or {},
        "grounded_map_sources": grounded_map_summary or {},
        "fit_setup": {
            "fit_resample_sec": FIT_RESAMPLE_SEC,
            "pv_fit_resample_sec": PV_FIT_RESAMPLE_SEC,
            "pv_effective_ratio_window": PV_EFFECTIVE_RATIO_WINDOW,
            "battery_restart_count": BATTERY_RESTART_COUNT,
            "motion_restart_count": MOTION_RESTART_COUNT,
            "joint_restart_count": JOINT_RESTART_COUNT,
            "battery_fit_maxiter": BATTERY_FIT_MAXITER,
            "motion_fit_maxiter": MOTION_FIT_MAXITER,
            "joint_fit_maxiter": JOINT_FIT_MAXITER,
            "priors": {
                "battery_e_nom_wh": BATTERY_PRIOR_E_NOM_WH,
                "motion_p_aux_w": MOTION_PRIOR_P_AUX_W,
                "motion_cda": MOTION_PRIOR_CDA,
                "motion_drive_eff_scale": MOTION_PRIOR_DRIVE_EFF_SCALE,
                "motion_headwind_gain": MOTION_PRIOR_HEADWIND_GAIN,
            },
            "measurement_filters": {
                "invalid_pack_voltage_min_v": INVALID_PACK_VOLTAGE_MIN_V,
                "rest_soc_voltage_min_v": REST_SOC_VOLTAGE_MIN_V,
                "rest_soc_current_max_a": REST_SOC_CURRENT_MAX_A,
                "rest_soc_speed_max_kmh": REST_SOC_SPEED_MAX_KMH,
                "rest_soc_sigma": REST_SOC_SIGMA,
            },
            "profile_consistency_fixes": {
                "fixed_mass_kg": float(fixed_mass_kg) if fixed_mass_kg is not None else None,
                "simulation_soc0_written": float(min(batt.soc0, 0.98)),
                "simulation_soc0_raw_fit": float(batt.soc0),
                "model_soc_max": 0.98,
                "live_autocal_aux_power_w_init": float(mot.p_aux_w),
                "profile_upper_max_iter": int(profile_upper_max_iter),
                "dv_max_kmhps_zero_means_disabled_penalty": True,
                "planning_race_km": float(planning_race_km) if planning_race_km is not None else None,
                "nominal_finish_soc_target": float(NOMINAL_FINISH_SOC_TARGET),
                "nominal_uncertainty_reserve_disabled": True,
            },
        },
        "race_distance": {
            "actual_retire_km": ACTUAL_RACE_END_KM,
            "official_classified_km": OFFICIAL_CLASSIFIED_DISTANCE_KM,
            "planning_full_course_km": float(planning_race_km) if planning_race_km is not None else None,
        },
        "bwsc2025_rules": {
            "control_stop_duration_sec": 1800,
            "rules_pdf": BWSC_RULES_URL,
            "route_notes_pdf": BWSC_ROUTE_NOTES_URL,
        },
        "sources": {
            "time_memo_pdf": str(TIME_MEMO_PDF),
            "points_pdf": str(POINTS_PDF),
            "battery_soc_pdf": str(BATTERY_SOC_PDF),
            "trouble_docx": str(TROUBLE_DOCX),
        },
    }
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return out_path


def write_current_maps_and_coefficients(
    package_dir: Path,
    profile_yaml: Path,
    map_assets: Dict[str, Path],
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    metrics: Dict[str, float],
    *,
    grounded_map_summary: Dict[str, object] | None = None,
    map_shape_fit: Dict[str, object] | None = None,
    post_refine: PostRefineResult | None = None,
    fit_plan: Dict[str, object] | None = None,
    output_path: Path | None = None,
    terminal_consistency_path: Path | None = None,
    fit_summary_path: Path | None = None,
    report_path: Path | None = None,
) -> Path:
    out_path = output_path or package_dir / "outputs" / "reports" / "current_maps_and_coefficients.md"
    ensure_dir(out_path.parent)
    package_name = package_dir.name
    profile_cfg = yaml.safe_load(profile_yaml.read_text(encoding="utf-8-sig")) or {}
    model_cfg = profile_cfg.get("model", {}) or {}
    sim_cfg = profile_cfg.get("simulation", {}) or {}
    profile_display = os.path.relpath(profile_yaml, ROOT).replace("\\", "/")
    rel_maps = {key: os.path.relpath(path, package_dir).replace("\\", "/") for key, path in map_assets.items()}
    grounded_yaml = str((grounded_map_summary or {}).get("summary_yaml", ""))
    terminal_consistency_path = terminal_consistency_path or (
        package_dir / "outputs" / "identification" / "terminal_soc_consistency.yaml"
    )
    terminal_consistency = (
        yaml.safe_load(terminal_consistency_path.read_text(encoding="utf-8")) or {}
        if terminal_consistency_path.exists()
        else {}
    )
    fit_plan = fit_plan or {}
    acceleration_fit = fit_plan.get("acceleration_observation_fit", {}) or {}
    grade_fit = fit_plan.get("grade_observation_fit", {}) or {}
    observation_lines = [
        f"- acceleration_enabled: `{bool(acceleration_fit.get('enabled', False))}`",
        f"- acceleration_adopted: `{bool(acceleration_fit.get('adopted', False))}`",
        f"- acceleration_filter: `{acceleration_fit.get('selected_filter_method', '')}`",
        f"- acceleration_filter_window_sec: `{acceleration_fit.get('selected_filter_window_sec', '')}`",
        f"- acceleration_lag_sec: `{acceleration_fit.get('selected_lag_sec', '')}`",
        f"- acceleration_holdout_day: `{acceleration_fit.get('holdout_day', '')}`",
        f"- acceleration_holdout_rmse_ratio: `{acceleration_fit.get('validation_rmse_ratio', '')}`",
        f"- grade_enabled: `{bool(grade_fit.get('enabled', False))}`",
        f"- grade_adopted: `{bool(grade_fit.get('adopted', False))}`",
        f"- grade_smoothing_window_km: `{grade_fit.get('selected_smoothing_window_km', '')}`",
        f"- grade_distance_offset_km: `{grade_fit.get('selected_distance_offset_km', '')}`",
        f"- grade_provisional_scale: `{grade_fit.get('selected_provisional_grade_scale', '')}`",
        f"- grade_holdout_day: `{grade_fit.get('holdout_day', '')}`",
        f"- grade_holdout_rmse_ratio: `{grade_fit.get('validation_rmse_ratio', '')}`",
        f"- adopted_route_profile_csv: `{grade_fit.get('adopted_route_profile_csv', '')}`",
    ]
    post_lines = []
    if post_refine is not None:
        post_lines = [
            f"- accepted: `{post_refine.accepted}`",
            f"- panel_gain_factor: `{post_refine.panel_gain_factor:.5f}`",
            f"- cda_factor: `{post_refine.cda_factor:.5f}`",
            f"- crr_factor: `{post_refine.crr_factor:.5f}`",
            f"- drive_eff_factor: `{post_refine.drive_eff_factor:.5f}`",
            f"- headwind_gain_factor: `{post_refine.headwind_gain_factor:.5f}`",
            f"- e_nom_factor: `{post_refine.e_nom_factor:.5f}`",
            f"- rint_factor: `{post_refine.rint_factor:.5f}`",
        ]
    map_shape_lines = []
    for map_name in (
        "panel_mppt_combined",
        "panel_eff_map",
        "mppt_eff_map",
        "drive_eff_map",
        "regen_eff_map",
        "rint_map",
        "ocv_soc_map",
    ):
        row = (map_shape_fit or {}).get(map_name, {})
        if not isinstance(row, dict) or not row:
            continue
        map_shape_lines.extend(
            [
                f"### {map_name}",
                f"- reason: {row.get('reason', '')}",
                f"- adopted: {row.get('adopted', 'not separately gated')}",
                f"- sample_count: {int(row.get('sample_count', 0) or 0)}",
                f"- correction_min: {row.get('correction_min', row.get('correction_min_v', 'n/a'))}",
                f"- correction_max: {row.get('correction_max', row.get('correction_max_v', 'n/a'))}",
                f"- rmse_before: {row.get('rmse_before', row.get('weighted_rmse_before_v', 'n/a'))}",
                f"- rmse_after: {row.get('rmse_after', row.get('weighted_rmse_after_v', 'n/a'))}",
                f"- holdout_group: {row.get('holdout_group', 'n/a')}",
                f"- training_sample_count: {row.get('training_sample_count', 'n/a')}",
                f"- validation_sample_count: {row.get('validation_sample_count', 'n/a')}",
                f"- validation_rmse_before: {row.get('validation_rmse_before', 'n/a')}",
                f"- validation_rmse_after: {row.get('validation_rmse_after', 'n/a')}",
                f"- validation_rmse_ratio: {row.get('validation_rmse_ratio', 'n/a')}",
            ]
        )
        adoption_reason = str(row.get("adoption_reason", "") or "").strip()
        if adoption_reason:
            map_shape_lines.append(f"- adoption_reason: {adoption_reason}")
        identifiability_note = str(row.get("identifiability_note", "") or "").strip()
        if identifiability_note:
            map_shape_lines.append(f"- identifiability_note: {identifiability_note}")
        map_shape_lines.append("")
    text = "\n".join(
        [
            f"# {package_name} current maps and coefficients",
            "",
            "## Active profile",
            f"- `{profile_display}`",
            "",
            "## Active maps",
            f"- drive_eff_map: `{rel_maps.get('drive_eff_map', '')}`",
            f"- drive_map_eco: `{rel_maps.get('drive_map_eco', '')}`",
            f"- drive_map_power: `{rel_maps.get('drive_map_power', '')}`",
            f"- regen_eff_map: `{rel_maps.get('regen_eff_map', '')}`",
            f"- regen_map_eco: `{rel_maps.get('regen_map_eco', '')}`",
            f"- regen_map_power: `{rel_maps.get('regen_map_power', '')}`",
            f"- rint_map: `{rel_maps.get('rint_map', '')}`",
            f"- ocv_soc_map: `{rel_maps.get('ocv_soc_map', '')}`",
            f"- panel_eff_map: `{rel_maps.get('panel_eff_map', '')}`",
            f"- mppt_eff_map: `{rel_maps.get('mppt_eff_map', '')}`",
            "",
            "## Grounded base map provenance",
            f"- summary_yaml: `{grounded_yaml}`",
            "",
            "## Adopted scalar coefficients",
            f"- operational_simulation_soc0: `{float(sim_cfg.get('soc0', float('nan'))):.6f}`",
            f"- fitted_replay_latent_soc0: `{batt.soc0:.6f}`",
            f"- panel_gain: `{pv.panel_gain:.6f}`",
            f"- tcell_gain_c_per_wm2: `{pv.tcell_gain_c_per_wm2:.6f}`",
            f"- solar_measurement_gain_to_pack: `{float(model_cfg.get('solar_measurement_gain_to_pack', 1.0)):.8f}`",
            f"- E_nom_Wh: `{batt.e_nom_wh:.3f}`",
            f"- Q_nom_Ah: `{float(model_cfg.get('Q_nom_Ah', 0.0)):.6f}`",
            f"- rint_scale: `{batt.rint_scale:.6f}`",
            f"- r_line_ohm: `{batt.r_line_ohm:.6f}`",
            f"- r_polarization_ohm: `{float(model_cfg.get('r_polarization_ohm', 0.0)):.6f}`",
            f"- polarization_tau_sec: `{float(model_cfg.get('polarization_tau_sec', 0.0)):.6f}`",
            f"- eta_charge: `{batt.eta_charge:.6f}`",
            f"- CdA: `{mot.cda:.6f}`",
            f"- Crr: `{mot.crr:.6f}`",
            f"- P_aux_w: `{mot.p_aux_w:.3f}`",
            f"- P_aux_stopped_w: `{float(model_cfg.get('P_aux_stopped', mot.p_aux_w)):.3f}`",
            f"- P_aux_night_w: `{float(model_cfg.get('P_aux_night', 0.0)):.3f}`",
            f"- V_min_v: `{float(model_cfg.get('V_min', float('nan'))):.3f}`",
            f"- V_max_v: `{float(model_cfg.get('V_max', float('nan'))):.3f}`",
            "- V_max_basis: `25 series cells x 4.35 V/cell product maximum; active OCV map must remain below this bound`",
            f"- grade_scale: `{mot.grade_scale:.6f}`",
            f"- drive_eff_scale: `{mot.drive_eff_scale:.6f}`",
            f"- regen_utilization: `{mot.regen_utilization:.6f}`",
            f"- regen_sample_count: `{mot.regen_sample_count}`",
            f"- regen_fit_rmse_w: `{mot.regen_fit_rmse_w:.3f}`",
            f"- headwind_gain: `{mot.headwind_gain:.6f}`",
            f"- air_density_mode: `{model_cfg.get('air_density_mode', 'constant')}`",
            f"- air_density_reference_pressure_pa: `{float(model_cfg.get('air_density_reference_pressure_pa', 101325.0)):.3f}`",
            "",
            "## Final replay metrics",
            f"- power_rmse_clean_w: `{float(metrics.get('power_rmse_clean_w', float('nan'))):.3f}`",
            f"- voltage_rmse_clean_v: `{float(metrics.get('voltage_rmse_clean_v', float('nan'))):.3f}`",
            f"- final_soc_pred: `{float(metrics.get('final_soc_pred', float('nan'))):.6f}`",
            f"- retire_anchor_soc_obs: `{float(metrics.get('retire_anchor_soc_obs', float('nan'))):.6f}`",
            f"- retire_anchor_soc_pred: `{float(metrics.get('retire_anchor_soc_pred', float('nan'))):.6f}`",
            f"- retire_anchor_soc_error: `{float(metrics.get('retire_anchor_soc_error', float('nan'))):.6f}`",
            "",
            "## Battery-conditioned replay metrics",
            "- source: observed pack power and current; isolates battery/state reproduction from weather/PV error",
            f"- power_rmse_clean_w: `{float(metrics.get('battery_conditional_power_rmse_clean_w', float('nan'))):.3f}`",
            f"- voltage_rmse_clean_v: `{float(metrics.get('battery_conditional_voltage_rmse_clean_v', float('nan'))):.3f}`",
            f"- final_soc_pred: `{float(metrics.get('battery_conditional_final_soc_pred', float('nan'))):.6f}`",
            f"- retire_anchor_soc_pred: `{float(metrics.get('battery_conditional_retire_anchor_soc_pred', float('nan'))):.6f}`",
            f"- retire_anchor_soc_error: `{float(metrics.get('battery_conditional_retire_anchor_soc_error', float('nan'))):.6f}`",
            "",
            "## End-to-end weather/PV replay metrics",
            f"- power_rmse_clean_w: `{float(metrics.get('end_to_end_power_rmse_clean_w', float('nan'))):.3f}`",
            f"- voltage_rmse_clean_v: `{float(metrics.get('end_to_end_voltage_rmse_clean_v', float('nan'))):.3f}`",
            f"- final_soc_pred: `{float(metrics.get('end_to_end_final_soc_pred', float('nan'))):.6f}`",
            f"- retire_anchor_soc_pred: `{float(metrics.get('end_to_end_retire_anchor_soc_pred', float('nan'))):.6f}`",
            "",
            "## Terminal SoC evidence gate",
            f"- evidence_interval_min: `{float(terminal_consistency.get('evidence_interval_min', float('nan'))):.6f}`",
            f"- evidence_interval_max: `{float(terminal_consistency.get('evidence_interval_max', float('nan'))):.6f}`",
            f"- spread_percentage_points: `{float(terminal_consistency.get('spread_percentage_points', float('nan'))):.3f}`",
            f"- high_precision_gate_pass: `{terminal_consistency.get('high_precision_gate_pass', 'not evaluated')}`",
            "",
            "## Observation alignment and route-grade audit",
            *observation_lines,
            "",
            "## Map-shape fit audit",
            *(map_shape_lines or ["- not available"]),
            "## Post refinement",
            *(post_lines or ["- accepted: `False`", "- note: post refinement not applied"]),
            "",
            "## Entry points",
            f"- fit summary: `{os.path.relpath(fit_summary_path, package_dir).replace(chr(92), '/') if fit_summary_path else f'outputs/identification/{package_name}_generic_fit_summary.yaml'}`",
            f"- report: `{os.path.relpath(report_path, package_dir).replace(chr(92), '/') if report_path else f'outputs/reports/{package_name}_generic_identification_report.pdf'}`",
        ]
    )
    out_path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return out_path


def run_forward_sim(profile_yaml: Path) -> Dict[str, Path]:
    subprocess.run(
        [
            os.fspath(Path(os.sys.executable)),
            os.fspath(ROOT / "scripts" / "solar_sim.py"),
            "--profile_yaml",
            os.fspath(profile_yaml),
        ],
        cwd=ROOT,
        check=True,
    )
    manifest = json.loads((OUT_PACKAGE / "outputs" / "prerace" / "latest_simulation_run.json").read_text(encoding="utf-8"))
    return {
        "summary_json": Path(ROOT / manifest["latest_manifest_json"]).resolve(),
        "out_csv": Path(ROOT / manifest["out_csv"]).resolve(),
        "detail_csv": Path(ROOT / manifest["detail_csv"]).resolve(),
        "plan_csv": Path(ROOT / manifest["plan_csv"]).resolve(),
        "report_html": Path(ROOT / manifest["report_html"]).resolve(),
        "resolved_yaml": Path(ROOT / manifest["resolved_yaml"]).resolve(),
    }


def load_profile_yaml(profile_yaml: Path) -> dict:
    with profile_yaml.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_model_from_profile_cfg(cfg: dict, profile_yaml: Path) -> SolarCarModel:
    base_dir = profile_yaml.parent
    mdl = cfg.get("model", {})
    pth = cfg.get("paths", {})
    params = Params(
        dt=float(cfg.get("mpc", {}).get("dt", 600.0)),
        rho=float(mdl.get("rho", 1.18)),
        air_density_mode=str(mdl.get("air_density_mode", "constant")),
        air_density_reference_pressure_pa=float(
            mdl.get("air_density_reference_pressure_pa", 101325.0)
        ),
        CdA=float(mdl.get("CdA", 0.093)),
        Crr=float(mdl.get("Crr", 0.005)),
        Crr_per_wheel=float(mdl.get("Crr_per_wheel", 0.0)),
        m=float(mdl.get("m", 224.0)),
        P_aux=float(mdl.get("P_aux", 8.0)),
        gear_eta=float(mdl.get("gear_eta", 1.0)),
        gear_ratio=float(mdl.get("gear_ratio", 1.0)),
        wheel_radius=float(mdl.get("wheel_radius", 0.2786)),
        wheel_count=int(mdl.get("wheel_count", 3)),
        driven_wheel_count=int(mdl.get("driven_wheel_count", mdl.get("wheel_count", 1))),
        motor_count=int(mdl.get("motor_count", 1)),
        motor_type=str(mdl.get("motor_type", "inwheel")),
        inverter_eta=float(mdl.get("inverter_eta", 0.98)),
        pv_area=float(mdl.get("pv_area", 6.0)),
        pv_eta_ref=float(mdl.get("pv_eta_ref", 0.24)),
        pv_mu_p=float(mdl.get("pv_mu_p", -0.0045)),
        mppt_eta=float(mdl.get("mppt_eta", 0.95)),
        panel_gain=float(mdl.get("panel_gain", 1.0)),
        pv_power_limit_w=float(mdl.get("pv_power_limit_w", 0.0)),
        E_nom_Wh=float(mdl.get("E_nom_Wh", 3055.0)),
        V_min=float(mdl.get("V_min", 75.0)),
        V_max=float(mdl.get("V_max", 108.75)),
        I_max=float(mdl.get("I_max", 40.0)),
        I_chg_min=float(mdl.get("I_chg_min", -16.5)),
        T_min=float(mdl.get("T_min", -20.0)),
        T_max=float(mdl.get("T_max", 60.0)),
        soc_min=float(mdl.get("soc_min", 0.1)),
        soc_max=float(mdl.get("soc_max", 0.98)),
        grade_scale=float(mdl.get("grade_scale", 1.0)),
        drive_eff_scale=float(mdl.get("drive_eff_scale", 1.0)),
        regen_eff_scale=float(mdl.get("regen_eff_scale", mdl.get("drive_eff_scale", 1.0))),
        regen_utilization=float(mdl.get("regen_utilization", 1.0)),
        rint_scale=float(mdl.get("rint_scale", 1.0)),
        rint_physical_min_ohm=float(mdl.get("rint_physical_min_ohm", 0.0)),
        rint_physical_max_ohm=float(mdl.get("rint_physical_max_ohm", 0.0)),
        r_line_ohm=float(mdl.get("r_line_ohm", 0.01)),
        eta_charge=float(mdl.get("eta_charge", 1.0)),
    )
    if map_overrides and {"rint_map", "r1_map", "tau_map"}.issubset(map_overrides):
        # The pulse-identified R0 map already contains the complete instantaneous
        # series path.  Lock it before pass 1 so road-log residuals cannot warp
        # R0 or add a second line resistance before build_model_from_map_assets().
        params.rint_includes_series_path = True
        params.rint_scale = 1.0
        params.r_line_ohm = 0.0

    def rel(key: str) -> str:
        raw = str(pth.get(key, "") or "").strip()
        return os.fspath((base_dir / raw).resolve()) if raw else ""

    return SolarCarModel(
        rel("drive_eff_map"),
        rel("regen_eff_map"),
        rel("rint_map"),
        params=params,
        panel_eff_map_path=rel("panel_eff_map"),
        mppt_eff_map_path=rel("mppt_eff_map"),
        drive_map_eco_path=rel("drive_map_eco"),
        drive_map_power_path=rel("drive_map_power"),
        regen_map_eco_path=rel("regen_map_eco"),
        regen_map_power_path=rel("regen_map_power"),
        ocv_soc_map_path=rel("ocv_soc_map"),
        r1_map_path=rel("r1_map"),
        tau_map_path=rel("tau_map"),
    )


def numerical_dpower_dv(base_model: SolarCarModel, mot: MotionFitResult, slope_pct: float, headwind_ms: float, solar_power_w: float, v_kmh: float) -> float:
    dv = 1.0
    p_hi = motion_power_prediction(
        v_kmh + dv, slope_pct, headwind_ms, solar_power_w, base_model,
        mot.cda, mot.crr, mot.p_aux_w, mot.grade_scale, mot.drive_eff_scale,
        regen_utilization=mot.regen_utilization,
    )
    p_lo = motion_power_prediction(
        max(0.0, v_kmh - dv), slope_pct, headwind_ms, solar_power_w, base_model,
        mot.cda, mot.crr, mot.p_aux_w, mot.grade_scale, mot.drive_eff_scale,
        regen_utilization=mot.regen_utilization,
    )
    return (p_hi - p_lo) / max(2.0 * dv / 3.6, 1.0e-6)


def shape_lower_plan(nominal_kmh: Iterable[float], dt_sec: float, start_kmh: float, accel_limit_kmhps: float, decel_limit_kmhps: float, deadband_kmh: float) -> List[float]:
    out = []
    prev = float(start_kmh)
    for raw in nominal_kmh:
        target = float(raw)
        max_up = accel_limit_kmhps * dt_sec
        max_down = decel_limit_kmhps * dt_sec
        target = min(target, prev + max_up)
        target = max(target, prev - max_down)
        if abs(target - prev) < deadband_kmh:
            target = prev
        out.append(target)
        prev = target
    return out


def generate_plan_products(profile_yaml: Path, route_profile: pd.DataFrame, weather_10min: pd.DataFrame, mot: MotionFitResult, sigma_power_w: float, sim_outputs: Dict[str, Path]) -> Dict[str, Path]:
    cfg = load_profile_yaml(profile_yaml)
    plan_csv = sim_outputs["plan_csv"]
    if not plan_csv.exists():
        raise FileNotFoundError(plan_csv)
    plan_df = pd.read_csv(plan_csv)
    plan_df["time_utc"] = pd.to_datetime(plan_df["time_utc"], format="mixed", utc=True)
    weather = weather_10min.copy()
    weather["time_utc"] = pd.to_datetime(weather["time"], format="mixed", utc=True)
    weather = weather.sort_values("time_utc")
    base_model = build_model_from_profile_cfg(cfg, profile_yaml)

    out_dir = OUT_PACKAGE / "outputs" / "plans"
    ensure_dir(out_dir)
    variants = []
    dt_fit = float(FIT_RESAMPLE_SEC)
    for plan_id, grp in plan_df.groupby("plan_id", sort=True):
        grp = grp.sort_values("plan_idx").copy()
        horizon_sec = grp["plan_dt_sec"].cumsum().to_numpy(dtype=float)
        sigma_v = []
        for row, tau_sec in zip(grp.itertuples(index=False), horizon_sec):
            slope_pct = float(interpolate_profile(route_profile, float(row.plan_s_km), "slope_pct", default=0.0))
            weather_idx = int(np.argmin(np.abs(weather["time_utc"] - row.time_utc)))
            solar_guess = float(
                weather.iloc[weather_idx].get(
                    "solar_power_w_model",
                    base_model.pv_power_mppt(float(weather.iloc[weather_idx]["GHI"]), float(weather.iloc[weather_idx]["Tcell_C"])),
                )
            )
            headwind = float(weather.iloc[weather_idx]["headwind_ms"])
            dPdv = numerical_dpower_dv(base_model, mot, slope_pct, headwind, solar_guess, float(row.plan_v_kmh))
            seg_sensitivity = abs(dPdv) * max(float(row.plan_dt_sec), 1.0) / 3600.0
            sigma_e = sigma_power_w * math.sqrt(max(tau_sec, dt_fit) * dt_fit) / 3600.0
            sigma_speed = 0.0 if seg_sensitivity <= 1.0e-6 else (sigma_e / seg_sensitivity) * 3.6
            sigma_v.append(float(np.clip(sigma_speed, 0.0, 25.0)))
        grp["sigma_speed_kmh"] = sigma_v
        grp["plan_v_conservative_kmh"] = np.clip(grp["plan_v_kmh"] - grp["sigma_speed_kmh"], 0.0, None)
        grp["plan_v_aggressive_kmh"] = grp["plan_v_kmh"] + grp["sigma_speed_kmh"]
        grp["horizon_sec"] = horizon_sec
        variants.append(grp)
    upper_three = pd.concat(variants, ignore_index=True)
    upper_three_csv = out_dir / f"{PACKAGE_NAME}_upper_three_plans.csv"
    upper_three.to_csv(upper_three_csv, index=False)

    lower_rows = []
    lower_dt = float(cfg.get("mpc", {}).get("lower_dt", 1.0))
    accel_limit = float(cfg.get("mpc", {}).get("lower_ref_accel_limit_kmhps", 1.2))
    decel_limit = float(cfg.get("mpc", {}).get("lower_ref_decel_limit_kmhps", 3.5))
    deadband = float(cfg.get("mpc", {}).get("lower_ref_deadband_kmh", 0.1))
    for plan_id, grp in upper_three.groupby("plan_id", sort=True):
        grp = grp.sort_values("plan_idx").copy()
        plan_start = pd.to_datetime(grp["time_utc"].iloc[0], utc=True)
        start_speed = float(grp["plan_v_kmh"].iloc[0])
        for variant_name, col in [
            ("conservative", "plan_v_conservative_kmh"),
            ("nominal", "plan_v_kmh"),
            ("aggressive", "plan_v_aggressive_kmh"),
        ]:
            nominal_seq = []
            for row in grp.itertuples(index=False):
                repeats = max(1, int(round(float(row.plan_dt_sec) / lower_dt)))
                nominal_seq.extend([float(getattr(row, col))] * repeats)
            shaped = shape_lower_plan(nominal_seq, lower_dt, start_speed, accel_limit, decel_limit, deadband)
            for idx, (raw_kmh, shaped_kmh) in enumerate(zip(nominal_seq, shaped)):
                lower_rows.append(
                    {
                        "plan_id": int(plan_id),
                        "variant": variant_name,
                        "time_utc": iso_z(plan_start + timedelta(seconds=idx * lower_dt)),
                        "step_sec": idx * lower_dt,
                        "speed_raw_kmh": raw_kmh,
                        "speed_shaped_kmh": shaped_kmh,
                    }
                )
    lower_csv = out_dir / f"{PACKAGE_NAME}_lower_three_plans.csv"
    pd.DataFrame(lower_rows).to_csv(lower_csv, index=False)

    plt.figure(figsize=(12, 7))
    for plan_id, grp in upper_three.groupby("plan_id", sort=True):
        x = grp["plan_s_km"].to_numpy(dtype=float)
        y0 = grp["plan_v_conservative_kmh"].to_numpy(dtype=float)
        y1 = grp["plan_v_aggressive_kmh"].to_numpy(dtype=float)
        ym = grp["plan_v_kmh"].to_numpy(dtype=float)
        label = pd.to_datetime(grp["time_utc"].iloc[0], utc=True).tz_convert(TIMEZONE_LOCAL).strftime("Plan %m/%d %H:%M")
        plt.fill_between(x, y0, y1, alpha=0.10)
        plt.plot(x, ym, linewidth=1.0, label=label)
    plt.xlabel("Route distance [km]")
    plt.ylabel("Upper plan speed [km/h]")
    plt.title("BWSC2025 fitted upper-plan envelopes")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=7, ncol=2)
    upper_plot = out_dir / f"{PACKAGE_NAME}_upper_three_plans.png"
    plt.tight_layout()
    plt.savefig(upper_plot, dpi=180)
    plt.close()

    return {
        "upper_three_csv": upper_three_csv,
        "lower_three_csv": lower_csv,
        "upper_plot": upper_plot,
    }


def plot_validation(replay_df: pd.DataFrame, out_dir: Path) -> Dict[str, Path]:
    ensure_dir(out_dir)
    plots = {}
    for name, y_obs, y_pred, ylabel in [
        ("battery_power", "battery_power_w_obs", "battery_power_w_pred", "Battery power [W]"),
        ("battery_voltage", "battery_voltage_v_obs", "battery_voltage_v_pred", "Battery voltage [V]"),
        ("solar_power", "solar_power_w_obs", "solar_power_w_model", "Solar power [W]"),
    ]:
        plt.figure(figsize=(12, 4.5))
        x = replay_df["s_km"].to_numpy(dtype=float)
        plt.plot(x, replay_df[y_obs].to_numpy(dtype=float), label="observed", linewidth=1.0)
        plt.plot(x, replay_df[y_pred].to_numpy(dtype=float), label="model", linewidth=1.0)
        plt.xlabel("Route distance [km]")
        plt.ylabel(ylabel)
        plt.title(name.replace("_", " ").title())
        plt.grid(True, alpha=0.25)
        plt.legend()
        out_path = out_dir / f"{name}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=180)
        plt.close()
        plots[name] = out_path

    plt.figure(figsize=(12, 4.5))
    plt.plot(replay_df["s_km"], replay_df["soc_pred"], linewidth=1.0, label="predicted soc")
    plt.xlabel("Route distance [km]")
    plt.ylabel("SOC [-]")
    plt.title("Predicted battery SOC over actual race segment")
    plt.grid(True, alpha=0.25)
    plt.legend()
    soc_plot = out_dir / "soc_pred.png"
    plt.tight_layout()
    plt.savefig(soc_plot, dpi=180)
    plt.close()
    plots["soc_pred"] = soc_plot
    return plots


def write_placeholder_plan_outputs(package_dir: Path) -> Dict[str, Path]:
    out_dir = package_dir / "outputs" / "plans"
    ensure_dir(out_dir)
    upper_csv = out_dir / f"{PACKAGE_NAME}_upper_three_plans.csv"
    lower_csv = out_dir / f"{PACKAGE_NAME}_lower_three_plans.csv"
    upper_csv.write_text("status,message\nskipped,solar_sim skipped\n", encoding="utf-8", newline="\n")
    lower_csv.write_text("status,message\nskipped,solar_sim skipped\n", encoding="utf-8", newline="\n")
    plot_path = out_dir / f"{PACKAGE_NAME}_upper_three_plans.png"
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    ax.axis("off")
    ax.text(0.5, 0.60, "solar_sim / upper plan generation skipped", ha="center", va="center", fontsize=15)
    ax.text(0.5, 0.35, "Fit-only package build completed.", ha="center", va="center", fontsize=12)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    return {
        "upper_three_csv": upper_csv,
        "lower_three_csv": lower_csv,
        "upper_plot": plot_path,
    }


def write_report_markdown(
    package_dir: Path,
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    metrics: Dict[str, float],
    sim_outputs: Dict[str, Path],
    plan_outputs: Dict[str, Path],
    *,
    post_refine: PostRefineResult | None = None,
    grounded_map_summary: Dict[str, object] | None = None,
    fixed_mass_kg: float | None = None,
    planning_race_km: float | None = None,
) -> Path:
    md_path = package_dir / "outputs" / "reports" / f"{PACKAGE_NAME}_report.md"
    ensure_dir(md_path.parent)
    text = f"""# BWSC2025 fitted package

## Sources scanned

- `{TIME_MEMO_PDF}`
- `{POINTS_PDF}`
- `{BATTERY_SOC_PDF}`
- `{TROUBLE_DOCX}`
- `{DISCHARGE_TEST_CSV}`
- `ZP_Data0824day1.csv` から `ZP_Data0829day6.csv`
- `route_100m_dem.csv`

## Rule check applied

- BWSC2025 official regulations: control stops are `30 min`
- Short dwells in the logs are therefore handled as actual non-control stops unless the stop label is `CS*`
- Nominal planning full-course distance: `{float(planning_race_km if planning_race_km is not None else 0.0):.2f} km`
- Actual retire distance for replay: `2831.0 km`
- Official classified distance reference: `2720.0 km`
- Rules PDF: `{BWSC_RULES_URL}`
- Route notes PDF: `{BWSC_ROUTE_NOTES_URL}`

## PV fit against observed route weather

- `effective irradiance source = archive weather corrected by observed PV ratio`
- `pv_fit_resample_sec = {PV_FIT_RESAMPLE_SEC}`
- `panel_gain = {pv.panel_gain:.4f}`
- `tcell_gain_c_per_wm2 = {pv.tcell_gain_c_per_wm2:.5f}`
- `solar RMSE = {pv.solar_rmse_w:.2f} W`

## Grounded base maps before MLE

- `battery OCV source = independently referenced long-rest ECM identification`
- `battery R0 source = independently referenced sub-second pack pulse identification`
- `motor map source = {MOTOR_DYNO_XLSX}`
- `panel source = {PANEL_SPEC_PDF}`
- `panel real-condition note = {PANEL_REAL_CONDITION_PDF}`
- `mppt source = {MPPT_MANUAL_PDF}`
- `grounded map summary yaml = {(grounded_map_summary or {}).get('summary_yaml', '')}`

## Battery fit

- `battery restart count = {BATTERY_RESTART_COUNT}`
- `E_nom prior = {BATTERY_PRIOR_E_NOM_WH:.1f} Wh`
- `soc0 = {batt.soc0:.4f}`
- `E_nom_Wh = {batt.e_nom_wh:.2f}`
- `Rint scale = {batt.rint_scale:.4f}`
- `R_line = {batt.r_line_ohm:.5f} ohm`
- `eta_charge = {batt.eta_charge:.4f}`
- `voltage RMSE = {batt.voltage_rmse_v:.3f} V`

## Motion fit

- `motion restart count = {MOTION_RESTART_COUNT}`
- `fit_resample_sec = {FIT_RESAMPLE_SEC}`
- `fixed mass = {float(fixed_mass_kg if fixed_mass_kg is not None else 0.0):.1f} kg`
- `CdA prior = {MOTION_PRIOR_CDA:.3f}`
- `P_aux prior = {MOTION_PRIOR_P_AUX_W:.1f} W`
- `CdA = {mot.cda:.5f}`
- `Crr = {mot.crr:.6f}`
- `P_aux = {mot.p_aux_w:.2f} W`
- `grade_scale = {mot.grade_scale:.4f}`
- `drive_eff_scale = {mot.drive_eff_scale:.4f}`
- `regen_utilization = {mot.regen_utilization:.4f}` (`n = {mot.regen_sample_count}`, downhill fit RMSE `{mot.regen_fit_rmse_w:.2f} W`)
- `headwind_gain = {mot.headwind_gain:.4f}`
- `power RMSE = {mot.power_rmse_w:.2f} W`

## Validation

- `power_rmse_clean_w = {metrics['power_rmse_clean_w']:.2f}`
- `power_mae_clean_w = {metrics['power_mae_clean_w']:.2f}`
- `power_rmse_fit_window_w = {metrics.get('power_rmse_fit_window_w', float('nan')):.2f}`
- `voltage_rmse_clean_v = {metrics['voltage_rmse_clean_v']:.3f}`
- `voltage_rmse_fit_window_v = {metrics.get('voltage_rmse_fit_window_v', float('nan')):.3f}`
- `final_soc_pred = {metrics['final_soc_pred']:.4f}`
- `retire_anchor_soc_obs = {metrics.get('retire_anchor_soc_obs', float('nan')):.4f}`
- `retire_anchor_soc_pred = {metrics.get('retire_anchor_soc_pred', float('nan')):.4f}`
- `retire_anchor_soc_error = {metrics.get('retire_anchor_soc_error', float('nan')):.4f}`
- `simulation.soc0 written = {min(batt.soc0, 0.98):.4f}`
- `live.autocal.aux_power_w_init = {mot.p_aux_w:.3f} W`

## Final scalar replay refinement

- `accepted = {bool(post_refine.accepted) if post_refine else False}`
- `panel_gain_factor = {float(post_refine.panel_gain_factor) if post_refine else 1.0:.5f}`
- `cda_factor = {float(post_refine.cda_factor) if post_refine else 1.0:.5f}`
- `crr_factor = {float(post_refine.crr_factor) if post_refine else 1.0:.5f}`
- `drive_eff_factor = {float(post_refine.drive_eff_factor) if post_refine else 1.0:.5f}`
- `headwind_gain_factor = {float(post_refine.headwind_gain_factor) if post_refine else 1.0:.5f}`
- `e_nom_factor = {float(post_refine.e_nom_factor) if post_refine else 1.0:.5f}`
- `rint_factor = {float(post_refine.rint_factor) if post_refine else 1.0:.5f}`

## Simulation outputs

- `profile forecast_csv = full-course nominal planning weather`
- `paths.observed_weather_csv = observed-route replay weather`
- `{sim_outputs['out_csv']}`
- `{sim_outputs['detail_csv']}`
- `{sim_outputs['plan_csv']}`
- `{sim_outputs['report_html']}`

## Plan outputs

- `{plan_outputs['upper_three_csv']}`
- `{plan_outputs['lower_three_csv']}`
- `{plan_outputs['upper_plot']}`
"""
    md_path.write_text(text, encoding="utf-8", newline="\n")
    return md_path


def write_report_tex(
    package_dir: Path,
    pv: PvFitResult,
    batt: BatteryFitResult,
    mot: MotionFitResult,
    metrics: Dict[str, float],
    validation_plots: Dict[str, Path],
    plan_outputs: Dict[str, Path],
    *,
    post_refine: PostRefineResult | None = None,
    grounded_map_summary: Dict[str, object] | None = None,
    fixed_mass_kg: float | None = None,
    planning_race_km: float | None = None,
) -> Path:
    report_dir = package_dir / "outputs" / "reports"
    ensure_dir(report_dir)
    tex_path = report_dir / f"{PACKAGE_NAME}_report.tex"
    rel_plot = {k: os.path.relpath(v, report_dir).replace("\\", "/") for k, v in validation_plots.items()}
    rel_plan_plot = os.path.relpath(plan_outputs["upper_plot"], report_dir).replace("\\", "/")
    tex = f"""
\\documentclass[a4paper,11pt]{{article}}
\\usepackage[top=18mm,bottom=22mm,left=18mm,right=18mm]{{geometry}}
\\usepackage{{fontspec}}
\\usepackage{{xeCJK}}
\\setmainfont{{Times New Roman}}
\\setCJKmainfont{{Yu Gothic}}
\\setmonofont{{Consolas}}
\\setCJKmonofont{{Yu Gothic}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{longtable}}
\\usepackage{{amsmath}}
\\usepackage{{array}}
\\usepackage[unicode]{{hyperref}}
\\usepackage{{float}}
\\hypersetup{{
  colorlinks=true,
  linkcolor=blue,
  urlcolor=blue,
  pdftitle={{BWSC2025 fitted package report}},
  pdfauthor={{Codex}}
}}
\\setlength{{\\parskip}}{{0.4em}}
\\setlength{{\\parindent}}{{1em}}
\\renewcommand{{\\arraystretch}}{{1.18}}
\\title{{BWSC2025 fitted package report}}
\\author{{solar\\_ws0129-main}}
\\date{{{REPORT_DATE}}}
\\begin{{document}}
\\maketitle

\\section{{目的}}
本資料は、BWSC2025 の実走行ログ・観測された PV 出力・走行地点に対応する気象アーカイブ・
トラブル記録を用いて、\\path{{project_packages/bwsc2025_public}} を複製した
  \\path{{project_packages/{PACKAGE_NAME}}} を構築した結果をまとめる。
この package では、実走 replay 用の observed-route weather と、
大会全体 planning 用の full-course nominal weather を分離している。

\\section{{規則確認}}
BWSC2025 公式規則では、control stop は 30 分である。
したがって、数分から十数分程度の停止は control stop とみなさず、
地点・ラベル・時系列メモにより non-control actual stop として分類した。
nominal planning の全工程距離は ${float(planning_race_km if planning_race_km is not None else 0.0):.2f}\\,\\mathrm{{km}}$ とし、
今回の replay では実走リタイア地点を $2831.0\\,\\mathrm{{km}}$ とし、
公式分類上の前 control stop 参考距離は $2720.0\\,\\mathrm{{km}}$ と併記する。

参照した公式資料:
\\begin{{itemize}}
  \\item Regulations: \\url{{{BWSC_RULES_URL}}}
  \\item Route notes: \\url{{{BWSC_ROUTE_NOTES_URL}}}
\\end{{itemize}}

\\section{{入力として走査した主資料}}
\\begin{{itemize}}
  \\item 時系列メモ: {TIME_MEMO_PDF.name}
  \\item 各ポイント資料: {POINTS_PDF.name}
  \\item バッテリー SoC 資料: {BATTERY_SOC_PDF.name}
  \\item トラブル資料: {TROUBLE_DOCX.name}
  \\item 放電試験 CSV: 2024\\_05\\_26\\_DischargeTest.csv
  \\item 日別 ZP 加工 CSV: ZP\\_Data0824day1.csv から ZP\\_Data0829day6.csv
  \\item ルート高低データ: route\\_100m\\_dem.csv
\\end{{itemize}}

\\section{{grounded base map の構築方針}}
MLE の前に、公開 placeholder map をそのまま使うのではなく、まず local 資料と理論式から base map を作り直した。
採用した grounding は次のとおりである。
\\begin{{itemize}}
  \\item OCV map: \\path{{{BATTERY_OCV_XLSX.name}}} の 0.2C 相当 loaded 電圧表に対し、
  この loaded 電圧表は OCV、瞬時抵抗、分極を分離できないため、pseudo-OCV 作成には使用しない。
  OCV map は独立 SoC 参照付きの長時間休止電圧を単調回帰し、独立 holdout に合格した曲線だけを採用する。
  \\item R0 map: sub-second の rested current pulse から pack 二端子の瞬時総抵抗を同定する。
  cell、tab、bus bar、contactor、fuse、配線の寄与は二端子試験だけでは分離不能なので、根拠なく分割しない。
  固定 40 m$\\Omega$/cell、loaded 電圧勾配、capacity-vs-temperature 表は使用せず、物理証拠 gate が不合格なら生成を停止する。
  \\item drive / power map: \\path{{{MOTOR_DYNO_XLSX.name}}} の
  ECO\\_LO / ECO\\_HI / PWM\\_LO / PWM\\_HI シートの測定効率 $\\eta_t$ を散布補間して作成した。
  \\item regen map: 回生の単独実測が無いため、drive map と charge-side loss から物理整合する下側 map を作った。
  \\item panel map: \\path{{{PANEL_SPEC_PDF.name}}} の bare-cell STC 効率
  $\\eta_{{ref}}={PANEL_BARE_EFF_REF:.3f}$ と
  \\path{{{PANEL_REAL_CONDITION_PDF.name}}} の温度係数 $-0.32\\%/\\!^\\circ\\mathrm{{C}}$ を採用した。
  \\item MPPT map: \\path{{{MPPT_MANUAL_PDF.name}}} の 500 W クラス昇圧 MPPT 仕様と、
  local note にある約 3\\% loss / 約 2 W self consumption を反映した。
\\end{{itemize}}
grounded asset の要約 YAML は
\\path{{{(grounded_map_summary or {}).get("summary_yaml", "")}}}
に保存している。

\\section{{前処理}}
まず、時系列メモから取り出した停車アンカー $(t_i, s_i)$ に対し、各区間の 5 秒速度ログを積分して
区間内の距離進行率を作り、これをアンカー距離へ写像した。
区間 $[t_i, t_{{i+1}}]$ でのサンプル $k$ の距離は、
\\[
  s_k = s_i + \\frac{{\\sum_{{j=i}}^k v_j \\Delta t_j}}{{\\sum_{{j=i}}^{{i+1}} v_j \\Delta t_j}} (s_{{i+1}} - s_i)
\\]
とした。停車区間では $s_k = s_i$ とした。

次に、\\path{{route_100m_dem.csv}} から距離に対する緯度経度・標高・勾配を補間した。
気象は Open-Meteo archive を 25 km ごとのルート点で取得し、時刻と距離の 2 次元補間で
各サンプルへ対応づけた。風はルート方位 $\\psi$ と気象風向 $\\phi$ から
\\[
  w_{{head}} = w \\cos(\\phi - \\psi)
\\]
で向かい風成分へ変換した。

さらに、観測 PV 出力 $P_{{pv}}^{{obs}}$ と archive weather から計算した基準 PV 出力
$P_{{pv}}^{{arch}}$ の比
\\[
  r_k = \\frac{{P_{{pv,k}}^{{obs}}}}{{\\max(P_{{pv,k}}^{{arch}}, 20)}}
\\]
を平滑化し、effective irradiance を
\\[
  G_{{eff,k}} = r_k G_{{arch,k}}
\\]
で再構成した。これにより、雲・姿勢・実配線損失の影響を archive weather のみでは取りこぼす問題を抑えた。
あわせて、パック電圧が ${INVALID_PACK_VOLTAGE_MIN_V:.0f}\\,\\mathrm{{V}}$ 未満のサンプルはセンサ断・電源断とみなし、
power / voltage fit の両方から除外した。

\\section{{PV パラメータの最尤推定}}
effective irradiance $G_{{eff,k}}$ と外気温 $T_{{a,k}}$ に対し、
\\[
  T_{{c,k}} = T_{{a,k}} + \\beta_T G_k
\\]
でセル温度を近似し、まず既存 panel / MPPT map から計算した基準 PV 出力
$P_{{pvb,k}}$ に対して
\\[
  P_{{pv,k}}^{{pred}} = k_{{pv}} P_{{pvb,k}}(G_k, T_{{c,k}})
\\]
を当てた。その後、残差から panel / MPPT map の shape correction
$S_{{pv}}(G, T_c)$ を separable log-warp として追加し、最終的には
\\[
  P_{{pv,k}}^{{pred,final}} = k_{{pv}} S_{{pv}}(G_k, T_{{c,k}}) P_{{pvb,k}}(G_k, T_{{c,k}})
\\]
を用いた。観測 PV 出力 $P_{{pv,k}}^{{obs}}$ に対する評価関数は
\\[
  \\mathcal{{L}}_{{PV}}(\\theta_{{PV}})
  = \\sum_k \\rho_{{Huber}}\\!\\left(P_{{pv,k}}^{{obs}} - P_{{pv,k}}^{{pred}}(\\theta_{{PV}})\\right)
\\]
とし、$\\theta_{{PV}} = (k_{{pv}}, \\beta_T)$ を推定した。PV fit は
$60\\,\\mathrm{{s}}$ resample 上で実行した。

\\section{{電池パラメータの最尤推定}}
電池側は観測パック電力 $P_k^{{obs}}$ と観測電流 $I_k^{{obs}}$ を入力として SoC と端子電圧を再生した。
SoC 更新は
\\[
  z_{{k+1}} = z_k - \\eta_{{chg}}(P_k^{{obs}}) \\frac{{P_k^{{obs}} \\Delta t_k / 3600}}{{E_{{nom}}}}
\\]
で与え、放電時は $\\eta_{{chg}} = 1$、充電時のみ $\\eta_{{chg}} = \\eta_{{charge}}$ とした。

放電実験から得た 25 直列換算の擬似 OCV 曲線を $\\mathrm{{OCV}}(z)$ とし、
shape-corrected Rint map $S_R(T,z)R_{{base}}(T,z)$ を
スケール $k_R$ と配線抵抗 $R_{{line}}$ で補正して
\\[
  V_k^{{pred}} = \\mathrm{{OCV}}(z_k) - I_k^{{obs}} \\left(k_R S_R(T_k, z_k) R_{{base}}(T_k, z_k) + R_{{line}}\\right)
\\]
とした。観測電圧 $V_k^{{obs}}$ に対し、ガウス雑音を仮定した負の対数尤度
\\[
  \\mathcal{{L}}_B(\\theta_B)
  = \\sum_k \\frac{{\\left(V_k^{{obs}} - V_k^{{pred}}(\\theta_B)\\right)^2}}{{2\\sigma_V^2}}
\\]
に、仕様ベースの事前条件
\\[
  \\mathcal{{R}}_B(\\theta_B)
  = \\lambda_E \\left(\\frac{{E_{{nom}} - 3011}}{{180}}\\right)^2
  + \\lambda_\\eta \\left(\\frac{{\\eta_{{charge}} - 0.955}}{{0.03}}\\right)^2
  + \\lambda_R \\left(\\frac{{k_R - 1.5}}{{0.8}}\\right)^2
  + \\lambda_l \\left(\\frac{{R_{{line}} - 0.015}}{{0.015}}\\right)^2
\\]
を加えた penalized objective
\\[
  \\mathcal{{J}}_B(\\theta_B) = \\mathcal{{L}}_B(\\theta_B) + \\mathcal{{R}}_B(\\theta_B)
\\]
を最小化して
$\\theta_B = (z_0, E_{{nom}}, k_R, R_{{line}}, \\eta_{{charge}})$
を求めた。さらに、低速・低電流・十分高い電圧の停止点では
\\[
  z_k^{{rest,obs}} = \\mathrm{{OCV}}^{{-1}}(V_k^{{obs}})
\\]
を SoC 観測値として併用し、容量と内部抵抗のドリフトを抑えた。
初期値を変えた {BATTERY_RESTART_COUNT} restart を行い、最良解を採用した。

\\section{{走行パラメータの最尤推定}}
走行側は、最終的に simulation / replay で用いる corrected PV モデル
$P_k^{{pv,model}}$ をそのまま使って駆動側を同定した。
観測電池出力 $P_k^{{pack,obs}}$ に対し、
\\[
  P_{{m,k}}
  = \\left(
      \\frac12 \\rho C_d A (v_k + k_w w_k)^2
      + m g C_{{rr}} \\cos\\theta_k
      + m g \\gamma_{{grade}} \\sin\\theta_k
    \\right) v_k + P_{{aux}}
\\]
を計算し、drive / regen map にはまず separable warp $S_\\eta(v,\\tau)$ を当て、
その上に残る全体スケール $k_\\eta$ を掛けた電気出力へ写した。
最終的なパック出力モデルは
\\[
  P_k^{{pack,pred}} = P_k^{{drive,el}} - P_k^{{pv}}
\\]
とした。ここで $P_k^{{pv}}$ は archive weather と PV fit から再計算している。

評価関数はガウス雑音を仮定した
\\[
  \\mathcal{{L}}_M(\\theta_M)
  = \\sum_k \\rho_{{Huber}}\\!\\left(P_k^{{pack,obs}} - P_k^{{pack,pred}}(\\theta_M)\\right)
\\]
であり、さらに
\\[
  \\mathcal{{R}}_M(\\theta_M)
  = \\lambda_{{CdA}} \\left(\\frac{{C_dA - 0.11}}{{0.02}}\\right)^2
  + \\lambda_{{aux}} \\left(\\frac{{P_{{aux}} - 21}}{{5}}\\right)^2
  + \\lambda_{{\\eta}} \\left(\\frac{{k_\\eta - 1.02}}{{0.05}}\\right)^2
  + \\lambda_w \\left(\\frac{{k_w - 0.12}}{{0.10}}\\right)^2
\\]
を加えた penalized objective
\\[
  \\mathcal{{J}}_M(\\theta_M) = \\mathcal{{L}}_M(\\theta_M) + \\mathcal{{R}}_M(\\theta_M)
\\]
を最小化した。
ここで車重はユーザー指定の
\\[
  m = {float(fixed_mass_kg if fixed_mass_kg is not None else 0.0):.1f}\\,\\mathrm{{kg}}
\\]
に固定して fit を行った。したがって今回の motion fit は、質量を動かして
誤差を吸収するのではなく、$C_dA, C_{{rr}}, P_{{aux}}, \\gamma_{{grade}}, k_\\eta, k_w$
の物理項で整合を取る設定である。
推定対象は
$\\theta_M = (C_dA, C_{{rr}}, P_{{aux}}, \\gamma_{{grade}}, k_\\eta, k_w)$
である。走行 fit は $120\\,\\mathrm{{s}}$ resample 上で {MOTION_RESTART_COUNT} restart 実行した。

\\section{{全行程 Joint Refinement}}
stagewise fit の後、実際に package が用いる replay 式そのもので 120 s 列全体を再生し、
電池・走行パラメータを同時に微修正した。joint objective は
\\[
  \\mathcal{{J}}_{{joint}}
  =
  \\alpha_P \\left(\\frac{{\\mathrm{{RMSE}}_P}}{{180}}\\right)^2
  +
  \\alpha_V \\left(\\frac{{\\mathrm{{RMSE}}_V}}{{4}}\\right)^2
  +
  \\alpha_E \\left(\\frac{{\\mathrm{{RMSE}}_{{E,25\\,km}}}}{{35}}\\right)^2
  +
  \\alpha_z \\frac1N \\sum_{{k \\in \\mathcal{{R}}}}
  \\left(\\frac{{z_k - z_k^{{rest,obs}}}}{{0.05}}\\right)^2
  +
  \\mathcal{{R}}_B + \\mathcal{{R}}_M
\\]
とし、ここで $\\mathcal{{R}}$ は停止中低電流の SoC アンカー集合である。
この段階で、局所残差だけでなく race-level のエネルギー整合も同時に詰めた。
joint refinement は {JOINT_RESTART_COUNT} restart、各 restart 最大 {JOINT_FIT_MAXITER} iteration で実行した。

\\section{{推定結果}}
\\begin{{longtable}}{{p{{0.34\\linewidth}}p{{0.24\\linewidth}}p{{0.28\\linewidth}}}}
\\toprule
項目 & 推定値 & 備考 \\\\
\\midrule
\\endhead
$k_{{pv}}$ [-] & {pv.panel_gain:.4f} & panel / MPPT 形状補正の上に残る PV 全体のスカラー補正 \\\\
$\\beta_T$ [C/(W/m$^2$)] & {pv.tcell_gain_c_per_wm2:.5f} & $T_{{c}} = T_{{amb}} + \\beta_T G$ の係数 \\\\
初期 SoC $z_0$ & {batt.soc0:.4f} & 実走スタート電圧と全行程の電圧整合から推定 \\\\
$E_{{nom}}$ [Wh] & {batt.e_nom_wh:.2f} & 充放電積分と電圧整合から推定 \\\\
$k_R$ [-] & {batt.rint_scale:.4f} & shape-corrected Rint map に対する全体倍率 \\\\
$R_{{line}}$ [$\\Omega$] & {batt.r_line_ohm:.5f} & 配線等の追加抵抗 \\\\
$\\eta_{{charge}}$ [-] & {batt.eta_charge:.4f} & 充電時の有効率 \\\\
$m$ [kg] & {float(fixed_mass_kg if fixed_mass_kg is not None else 0.0):.1f} & ユーザー指定値に固定して同定 \\\\
$C_dA$ [m$^2$] & {mot.cda:.5f} & 実走電力に対する最尤値 \\\\
$C_{{rr}}$ [-] & {mot.crr:.6f} & 実走電力に対する最尤値 \\\\
$P_{{aux}}$ [W] & {mot.p_aux_w:.2f} & 補機負荷 \\\\
$\\gamma_{{grade}}$ [-] & {mot.grade_scale:.4f} & 勾配寄与の補正係数 \\\\
$k_\\eta$ [-] & {mot.drive_eff_scale:.4f} & shape-corrected drive / regen map に対する全体倍率 \\\\
$u_{{regen}}$ [-] & {mot.regen_utilization:.4f} & 負の機械仕事のうち実際に電気回生へ利用する割合 \\\\
$k_w$ [-] & {mot.headwind_gain:.4f} & 向かい風露出補正係数 \\\\
\\bottomrule
\\end{{longtable}}

\\section{{再現性評価}}
クリーン区間での誤差指標は以下のとおり。
\\begin{{longtable}}{{p{{0.40\\linewidth}}p{{0.20\\linewidth}}}}
\\toprule
指標 & 値 \\\\
\\midrule
\\endhead
PV 出力 RMSE [W] & {pv.solar_rmse_w:.2f} \\\\
Joint fit RMSE (120 s clean) [W] & {mot.power_rmse_w:.2f} \\\\
Replay RMSE (5 s clean) [W] & {metrics['power_rmse_clean_w']:.2f} \\\\
Replay RMSE (120 s clean) [W] & {metrics.get('power_rmse_fit_window_w', float('nan')):.2f} \\\\
Replay MAE (5 s clean) [W] & {metrics['power_mae_clean_w']:.2f} \\\\
電圧 RMSE (5 s clean) [V] & {metrics['voltage_rmse_clean_v']:.3f} \\\\
電圧 RMSE (120 s clean) [V] & {metrics.get('voltage_rmse_fit_window_v', float('nan')):.3f} \\\\
最終予測 SoC [-] & {metrics['final_soc_pred']:.4f} \\\\
2831 km 観測推定 SoC [-] & {metrics.get('retire_anchor_soc_obs', float('nan')):.4f} \\\\
2831 km 予測 SoC [-] & {metrics.get('retire_anchor_soc_pred', float('nan')):.4f} \\\\
2831 km SoC 誤差 [-] & {metrics.get('retire_anchor_soc_error', float('nan')):.4f} \\\\
最終再構成距離 [km] & {metrics['final_distance_km']:.1f} \\\\
\\bottomrule
\\end{{longtable}}

\\section{{最終 scalar replay 再同定}}
grounded map と 2 段の MLE の後に、full 5 s replay 上で
panel gain, CdA, Crr, drive efficiency scalar, headwind exposure,
usable battery energy, Rint scale の 7 次元だけを constrained に微修正した。
この段は map 自体の根拠を置き換えるものではなく、
grounded map を土台にした posterior scalar closing step として扱う。

\\begin{{longtable}}{{p{{0.55\\linewidth}}p{{0.18\\linewidth}}}}
\\toprule
項目 & 値 \\\\
\\midrule
\\endhead
accepted & {bool(post_refine.accepted) if post_refine else False} \\\\
panel gain factor [-] & {float(post_refine.panel_gain_factor) if post_refine else 1.0:.5f} \\\\
CdA factor [-] & {float(post_refine.cda_factor) if post_refine else 1.0:.5f} \\\\
Crr factor [-] & {float(post_refine.crr_factor) if post_refine else 1.0:.5f} \\\\
drive efficiency factor [-] & {float(post_refine.drive_eff_factor) if post_refine else 1.0:.5f} \\\\
headwind factor [-] & {float(post_refine.headwind_gain_factor) if post_refine else 1.0:.5f} \\\\
$E_{{nom}}$ factor [-] & {float(post_refine.e_nom_factor) if post_refine else 1.0:.5f} \\\\
$R_{{int}}$ factor [-] & {float(post_refine.rint_factor) if post_refine else 1.0:.5f} \\\\
\\bottomrule
\\end{{longtable}}

\\section{{不確かさつき upper / lower plan}}
実走再現の clean 区間で得たパック出力残差 $\\varepsilon_k$ を
$\\varepsilon_k \\sim \\mathcal{{N}}(0, \\sigma_P^2)$ とみなし、
予見時間 $\\tau$ の累積エネルギー不確かさを
\\[
  \\mathrm{{Var}}[\\Delta E(\\tau)] = \\tau \\Delta t \\sigma_P^2 / 3600^2
\\]
で近似した。さらに、各 upper plan セグメントに対し
\\[
  \\sigma_{{v,j}} \\approx
  \\frac{{\\sigma_P \\sqrt{{\\tau_j \\Delta t}} / 3600}}
       {{\\left|\\partial E_j / \\partial v_j\\right|}}
\\]
として速度の標準偏差へ写像し、\\emph{{conservative / nominal / aggressive}} の
3 本の upper plan を生成した。lower plan は profile の
\\path{{lower\\_ref\\_accel\\_limit\\_kmhps}},
\\path{{lower\\_ref\\_decel\\_limit\\_kmhps}},
\\path{{lower\\_ref\\_deadband\\_kmh}}
で 1 Hz に整形した。

\\section{{図}}
\\begin{{figure}}[H]
  \\centering
  \\includegraphics[width=0.92\\linewidth]{{{rel_plot['battery_power']}}}
  \\caption{{観測電池出力とモデル電池出力}}
\\end{{figure}}

\\begin{{figure}}[H]
  \\centering
  \\includegraphics[width=0.92\\linewidth]{{{rel_plot['battery_voltage']}}}
  \\caption{{観測電圧とモデル電圧}}
\\end{{figure}}

\\begin{{figure}}[H]
  \\centering
  \\includegraphics[width=0.92\\linewidth]{{{rel_plot['solar_power']}}}
  \\caption{{観測 PV 出力と archive weather から再計算した PV 出力}}
\\end{{figure}}

\\begin{{figure}}[H]
  \\centering
  \\includegraphics[width=0.92\\linewidth]{{{rel_plan_plot}}}
  \\caption{{upper plan の 3 プラン重ね合わせ}}
\\end{{figure}}

\\section{{出力所在}}
主要成果物は次に保存した。
\\begin{{itemize}}
  \\item fitted package: \\path{{project_packages/{PACKAGE_NAME}}}
  \\item replay validation CSV: \\path{{project_packages/{PACKAGE_NAME}/data/observed/bwsc2025_replay_validation_5s.csv}}
  \\item fitted weather CSV: \\path{{project_packages/{PACKAGE_NAME}/data/weather/bwsc2025_observed_weather_10min.csv}}
  \\item fitted maps: \\path{{project_packages/{PACKAGE_NAME}/maps/}}
  \\item upper / lower / 3-plan CSV: \\path{{project_packages/{PACKAGE_NAME}/outputs/plans/}}
\\end{{itemize}}

\\section{{補足}}
PV 系は race log だけでは panel と MPPT の寄与を完全には分離できないため、
solar-chain 全体の補正面をまず同定し、その対数補正量を panel 側へ {MAP_SHAPE_PANEL_MPPT_PANEL_SHARE:.2f}、
MPPT 側へ {1.0 - MAP_SHAPE_PANEL_MPPT_PANEL_SHARE:.2f} の比率で配分した。
一方、drive / regen / Rint については、各マップ軸に沿った滑らかな separable warp を明示的に推定している。
したがって今回強く同定できているのは
\\emph{{panel gain・cell temperature gain・panel/MPPT 形状補正・Rint 形状補正・drive/regen 形状補正・電池有効量・追加配線抵抗・充電効率・CdA・Crr・補機負荷・勾配補正・駆動効率スカラー}}
である。

今回の profile では、fit で得た初期 SoC が model 上限を超えないよう
\\path{{simulation.soc0}} を \\path{{model.soc_max}} 以下へクリップし、
\\path{{live.autocal.aux_power_w_init}} は \\path{{model.P_aux}} と一致させた。
また、\\path{{mpc.dv_max_kmhps=0.0}} は実装上「速度変化禁止」ではなく
「速度変化制約ペナルティの無効化」を意味する。

\\end{{document}}
"""
    tex_path.write_text(textwrap.dedent(tex).strip() + "\n", encoding="utf-8", newline="\n")
    return tex_path


def compile_tex(tex_path: Path, *, require_pdf: bool | None = None) -> Path:
    """Compile a TeX report without discarding completed numerical work on compute nodes.

    GPU/CPU batch nodes commonly omit TeX Live.  In that environment the generated
    ``.tex`` file is still a complete, reproducible report source and can be compiled
    after the run is synchronized to the operator PC.  Set
    ``MPCEMS_REQUIRE_TEX_PDF=1`` (or pass ``require_pdf=True``) when a missing or
    failed compiler must make the pipeline fail.
    """
    pdf_path = tex_path.with_suffix(".pdf")
    if require_pdf is None:
        require_pdf = str(os.environ.get("MPCEMS_REQUIRE_TEX_PDF", "0")).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
    compiler = shutil.which("xelatex")
    if compiler is None:
        message = (
            f"xelatex is not installed; retained report source for local compilation: {tex_path}"
        )
        if require_pdf:
            raise FileNotFoundError(message)
        print(f"[report] WARNING: {message}", flush=True)
        return pdf_path
    for _ in range(2):
        res = subprocess.run(
            [compiler, "-interaction=nonstopmode", tex_path.name],
            cwd=tex_path.parent,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode != 0 and not pdf_path.exists():
            if require_pdf:
                raise subprocess.CalledProcessError(res.returncode, res.args)
            print(
                f"[report] WARNING: xelatex failed with status {res.returncode}; "
                f"retained report source: {tex_path}",
                flush=True,
            )
            return pdf_path
    if not pdf_path.exists():
        if require_pdf:
            raise FileNotFoundError(pdf_path)
        print(f"[report] WARNING: PDF was not produced; retained report source: {tex_path}", flush=True)
    return pdf_path


def write_package_readme(package_dir: Path, pv: PvFitResult, batt: BatteryFitResult, mot: MotionFitResult) -> Path:
    readme = package_dir / "README.md"
    text = f"""# {PACKAGE_NAME}

This package duplicates `bwsc2025_public` and replaces it with a log-fitted BWSC2025 profile.

## Main entry

- Profile: `project_packages/{PACKAGE_NAME}/profile.yaml`

## Included

- Reconstructed 5 s observed log with route / weather alignment
- Archive-weather 10 min CSV for replay-oriented simulation
- Fitted PV summary:
  - `panel_gain = {pv.panel_gain:.4f}`
  - `tcell_gain_c_per_wm2 = {pv.tcell_gain_c_per_wm2:.5f}`
- Fitted battery summary:
  - `soc0 = {batt.soc0:.4f}`
  - `E_nom_Wh = {batt.e_nom_wh:.2f}`
  - `Rint scale = {batt.rint_scale:.4f}`
- Fitted motion summary:
  - `CdA = {mot.cda:.5f}`
  - `Crr = {mot.crr:.6f}`
  - `P_aux = {mot.p_aux_w:.2f} W`
  - `headwind_gain = {mot.headwind_gain:.4f}`

## PowerShell example

```powershell
.\\SolarSim.ps1 -Profile project_packages/{PACKAGE_NAME}/profile.yaml -Action simulate
```
"""
    readme.write_text(text, encoding="utf-8", newline="\n")
    return readme


def main() -> None:
    global SRC_PACKAGE_NAME, PACKAGE_NAME, SRC_PACKAGE, OUT_PACKAGE, REPORT_DATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-name", default=DEFAULT_PACKAGE_NAME)
    ap.add_argument("--source-package", default=DEFAULT_SRC_PACKAGE_NAME)
    ap.add_argument("--report-date", default=REPORT_DATE)
    ap.add_argument("--fixed-mass-kg", type=float, default=DEFAULT_FIXED_MASS_KG)
    ap.add_argument("--profile-upper-max-iter", type=int, default=DEFAULT_PROFILE_UPPER_MAX_ITER)
    ap.add_argument("--skip-sim", action="store_true")
    args = ap.parse_args()

    SRC_PACKAGE_NAME = str(args.source_package)
    PACKAGE_NAME = str(args.package_name)
    SRC_PACKAGE = ROOT / "project_packages" / SRC_PACKAGE_NAME
    OUT_PACKAGE = ROOT / "project_packages" / PACKAGE_NAME
    REPORT_DATE = str(args.report_date)

    log_stage("prepare output package")
    if OUT_PACKAGE.exists():
        remove_tree_force(OUT_PACKAGE)
    shutil.copytree(SRC_PACKAGE, OUT_PACKAGE)

    log_stage("load base config")
    base_cfg, public_seed_model = base_model_from_public_profile(fixed_mass_kg=float(args.fixed_mass_kg))
    log_stage("build grounded base maps from measured data and specification documents")
    grounded_map_assets, grounded_map_summary = build_grounded_map_assets(
        base_cfg,
        OUT_PACKAGE / "outputs" / "identification" / "grounded_base_maps",
        pv_area_m2=float(public_seed_model.p.pv_area),
    )
    _, base_model = base_model_from_public_profile(
        fixed_mass_kg=float(args.fixed_mass_kg),
        map_overrides=grounded_map_assets,
    )
    ocv_csv = Path(grounded_map_assets["ocv_soc_map"])
    ocv_df = pd.read_csv(ocv_csv)
    log_stage("load source logs")
    anchors = load_event_anchors()
    log_stage("read processed day logs")
    raw_logs = load_processed_day_logs()
    log_stage("reconstruct distance from anchors")
    logs = apply_distance_reconstruction(raw_logs, anchors)
    log_stage("load route DEM")
    dem, route_profile, route_waypoints = load_route_dem()
    planning_race_km = planning_race_km_from_route(route_profile)
    log_stage("attach route geometry")
    logs = attach_route_geometry(logs, dem)
    log_stage("apply exclusion flags")
    logs = apply_exclusion_flags(logs)

    log_stage("fetch archive weather along route")
    weather_cache = OUT_PACKAGE / "outputs" / "weather_cache" / "route_weather_archive.csv"
    weather_points = fetch_route_weather_cache(
        dem,
        weather_cache,
        NOMINAL_WEATHER_FETCH_START_DATE,
        NOMINAL_WEATHER_FETCH_END_DATE,
        max_s_km=planning_race_km,
    )
    logs_weather = attach_archive_weather(logs, weather_points)
    retire_anchor = build_retire_anchor(logs_weather, ocv_df, base_model)
    log_stage("build observed-PV irradiance diagnostic (pass 1; not used as a fit input)")
    logs = build_effective_weather(logs_weather, base_model)
    log_stage("fit moving PV parameters against independent archive GHI (pass 1)")
    pv_fit = fit_pv_parameters(logs, base_model, irradiance_source="GHI_archive", operating_state="moving")
    pv_fit = fit_stop_tilt_fraction(logs, base_model, pv_fit)
    logs = attach_archive_pv_model(logs, base_model, pv_fit, irradiance_source="GHI_archive")

    log_stage("fit battery / motion parameters from grounded base model")
    fit_df = resample_for_fit(logs)
    log_stage("fit battery parameters (pass 1)")
    batt_stage_pre = fit_battery_parameters(
        fit_df,
        ocv_df,
        base_model,
        terminal_anchor=retire_anchor,
        restart_count=3,
        maxiter=60,
        fit_stride=2,
    )
    log_stage("fit motion parameters (pass 1)")
    mot_stage_pre = fit_motion_parameters(
        fit_df,
        base_model,
        restart_count=4,
        maxiter=70,
        fit_stride=2,
    )
    log_stage("jointly refine battery and motion parameters on whole-race replay (pass 1)")
    batt_fit_pre, mot_fit_pre, joint_info_pre = joint_refine_parameters(
        fit_df,
        ocv_df,
        base_model,
        batt_stage_pre,
        mot_stage_pre,
        terminal_anchor=retire_anchor,
        restart_count=3,
        random_start_count=4,
        local_topk=2,
        maxiter=25,
        fit_stride=2,
    )
    logs["headwind_effective_ms"] = logs["headwind_archive_ms"] * float(mot_fit_pre.headwind_gain)
    log_stage("replay fitted model over observed route (pass 1)")
    replay_df_pre = joint_replay(logs, ocv_df, base_model, batt_fit_pre, mot_fit_pre)
    metrics_pre = metrics_from_replay(replay_df_pre)
    metrics_pre.update(retire_anchor_metrics(replay_df_pre, ocv_df, base_model, batt_fit_pre))

    log_stage("fit low-dimensional map shape corrections from pass-1 replay residuals")
    map_shape_fit = fit_map_shapes(logs, fit_df, replay_df_pre, base_model, pv_fit, batt_fit_pre, mot_fit_pre, ocv_df)
    map_assets = write_scaled_maps(
        grounded_map_assets,
        OUT_PACKAGE / "maps",
        shape_fits=map_shape_fit,
    )
    shaped_model = build_model_from_map_assets(base_model, map_assets)

    log_stage("build observed-PV irradiance diagnostic with shape-corrected maps (pass 2)")
    logs = build_effective_weather(logs_weather, shaped_model)
    log_stage("fit moving PV parameters against independent archive GHI (pass 2)")
    pv_fit = fit_pv_parameters(logs, shaped_model, irradiance_source="GHI_archive", operating_state="moving")
    pv_fit = fit_stop_tilt_fraction(logs, shaped_model, pv_fit)
    logs = attach_archive_pv_model(logs, shaped_model, pv_fit, irradiance_source="GHI_archive")
    fit_df = resample_for_fit(logs)
    log_stage("fit battery parameters (pass 2)")
    batt_stage = fit_battery_parameters(
        fit_df,
        ocv_df,
        shaped_model,
        terminal_anchor=retire_anchor,
        restart_count=4,
        maxiter=80,
        fit_stride=1,
    )
    log_stage("fit motion parameters (pass 2)")
    mot_stage = fit_motion_parameters(
        fit_df,
        shaped_model,
        restart_count=5,
        maxiter=100,
        fit_stride=1,
    )
    log_stage("jointly refine battery and motion parameters on whole-race replay (pass 2)")
    batt_fit, mot_fit, joint_info = joint_refine_parameters(
        fit_df,
        ocv_df,
        shaped_model,
        batt_stage,
        mot_stage,
        terminal_anchor=retire_anchor,
        restart_count=4,
        random_start_count=6,
        local_topk=3,
        maxiter=40,
        fit_stride=1,
    )
    logs["headwind_effective_ms"] = logs["headwind_archive_ms"] * float(mot_fit.headwind_gain)
    log_stage("replay fitted model over observed route (pass 2)")
    replay_df = joint_replay(logs, ocv_df, shaped_model, batt_fit, mot_fit)
    metrics = metrics_from_replay(replay_df)
    metrics.update(retire_anchor_metrics(replay_df, ocv_df, shaped_model, batt_fit))

    log_stage("final low-dimensional scalar replay refinement")
    pv_fit, batt_fit, mot_fit, metrics, logs, replay_df, post_refine = post_refine_replay_scalars(
        logs,
        ocv_df,
        shaped_model,
        pv_fit,
        batt_fit,
        mot_fit,
        metrics,
    )

    log_stage("write fitted assets and profile")
    route_assets = write_route_assets(
        route_profile,
        route_waypoints,
        OUT_PACKAGE / "data" / "route",
        planning_race_km=planning_race_km,
    )
    actual_stop_yaml = OUT_PACKAGE / "data" / "race" / "bwsc2025_actual_stops.yaml"
    planning_stop_yaml = OUT_PACKAGE / "data" / "race" / "bwsc2025_control_stops.yaml"
    actual_schedule_yaml = OUT_PACKAGE / "data" / "race" / "bwsc2025_actual_drive_schedule.yaml"
    planning_schedule_yaml = OUT_PACKAGE / "data" / "race" / "bwsc2025_drive_schedule.yaml"
    write_stops_yaml(actual_stop_yaml)
    write_control_stops_yaml(planning_stop_yaml)
    stop_catalog_csv = write_stop_catalog_csv(OUT_PACKAGE / "data" / "race" / "bwsc2025_stop_catalog.csv")
    write_drive_schedule_yaml(actual_schedule_yaml)
    observed_weather_csv = OUT_PACKAGE / "data" / "weather" / "bwsc2025_observed_weather_10min.csv"
    weather_10min = write_observed_weather_csv(logs, observed_weather_csv)
    planning_weather_csv = write_nominal_planning_weather_grid_csv(
        weather_points,
        OUT_PACKAGE / "data" / "weather" / "bwsc2025_nominal_fullcourse_weather_grid.csv",
        pv_fit,
        mot_fit,
    )
    log_assets = write_normalized_logs(logs, replay_df, OUT_PACKAGE)

    profile_yaml = write_profile(
        base_cfg,
        OUT_PACKAGE,
        route_assets,
        planning_weather_csv,
        planning_stop_yaml,
        planning_schedule_yaml,
        observed_weather_csv,
        actual_stop_yaml,
        actual_schedule_yaml,
        map_assets,
        Path(map_assets["ocv_soc_map"]),
        pv_fit,
        batt_fit,
        mot_fit,
        fixed_mass_kg=float(args.fixed_mass_kg),
        profile_upper_max_iter=int(args.profile_upper_max_iter),
        planning_race_km=planning_race_km,
    )
    write_fit_summary_yaml(
        OUT_PACKAGE,
        pv_fit,
        batt_fit,
        mot_fit,
        metrics,
        batt_stage,
        mot_stage,
        joint_info,
        map_shape_fit,
        metrics_pre,
        post_refine=post_refine,
        grounded_map_summary=grounded_map_summary,
        retire_anchor=retire_anchor,
        fixed_mass_kg=float(args.fixed_mass_kg),
        profile_upper_max_iter=int(args.profile_upper_max_iter),
        planning_race_km=planning_race_km,
    )
    write_current_maps_and_coefficients(
        OUT_PACKAGE,
        profile_yaml,
        map_assets,
        pv_fit,
        batt_fit,
        mot_fit,
        metrics,
        grounded_map_summary=grounded_map_summary,
        post_refine=post_refine,
    )
    write_package_readme(OUT_PACKAGE, pv_fit, batt_fit, mot_fit)

    if args.skip_sim:
        log_stage("skip solar_sim and upper/lower plan generation")
        sim_outputs = {
            "summary_json": OUT_PACKAGE / "outputs" / "reports" / "simulation_skipped.json",
            "out_csv": OUT_PACKAGE / "outputs" / "reports" / "simulation_skipped.csv",
            "detail_csv": OUT_PACKAGE / "outputs" / "reports" / "simulation_detail_skipped.csv",
            "plan_csv": OUT_PACKAGE / "outputs" / "reports" / "plan_skipped.csv",
            "report_html": OUT_PACKAGE / "outputs" / "reports" / "simulation_skipped.html",
            "resolved_yaml": profile_yaml,
        }
        plan_outputs = write_placeholder_plan_outputs(OUT_PACKAGE)
    else:
        log_stage("run solar_sim replay / prerace simulation")
        sim_outputs = run_forward_sim(profile_yaml)
        log_stage("generate upper / lower / 3-plan products")
        plan_outputs = generate_plan_products(profile_yaml, route_profile, weather_10min, mot_fit, mot_fit.residual_sigma_w, sim_outputs)
    log_stage("render validation plots and reports")
    validation_plots = plot_validation(replay_df, OUT_PACKAGE / "outputs" / "reports" / "figures")
    write_report_markdown(
        OUT_PACKAGE,
        pv_fit,
        batt_fit,
        mot_fit,
        metrics,
        sim_outputs,
        plan_outputs,
        post_refine=post_refine,
        grounded_map_summary=grounded_map_summary,
        fixed_mass_kg=float(args.fixed_mass_kg),
        planning_race_km=planning_race_km,
    )
    tex_path = write_report_tex(
        OUT_PACKAGE,
        pv_fit,
        batt_fit,
        mot_fit,
        metrics,
        validation_plots,
        plan_outputs,
        post_refine=post_refine,
        grounded_map_summary=grounded_map_summary,
        fixed_mass_kg=float(args.fixed_mass_kg),
        planning_race_km=planning_race_km,
    )
    pdf_path = compile_tex(tex_path)

    summary = {
        "package_dir": str(OUT_PACKAGE),
        "profile_yaml": str(profile_yaml),
        "stop_catalog_csv": str(stop_catalog_csv),
        "observed_log_csv": str(log_assets["observed_csv"]),
        "fit_dataset_csv": str(log_assets["fit_csv"]),
        "replay_validation_csv": str(log_assets["replay_csv"]),
        "simulation_csv": str(sim_outputs["out_csv"]),
        "simulation_detail_csv": str(sim_outputs["detail_csv"]),
        "upper_plan_csv": str(plan_outputs["upper_three_csv"]),
        "lower_plan_csv": str(plan_outputs["lower_three_csv"]),
        "report_tex": str(tex_path),
        "report_pdf": str(pdf_path),
    }
    out_json = OUT_PACKAGE / "outputs" / "reports" / f"{PACKAGE_NAME}_locations.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log_stage(f"done: {pdf_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
