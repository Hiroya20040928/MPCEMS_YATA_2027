#!/usr/bin/env python3
import argparse
import csv
import copy
import gzip
import hashlib
import html
import json
import math
import time
import os
import subprocess
import sys
import traceback
from collections import deque
from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import datetime, timedelta, timezone

# Avoid one OpenBLAS thread pool per simulator subprocess.  The upper solver
# already controls its own parallel work, while oversized BLAS pools can fail
# allocations when mesh cases or tests run concurrently.
_numeric_threads = str(os.environ.get("SOLAR_NUMERIC_THREADS", "1"))
for _thread_variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = _numeric_threads

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mpc_solarcar.model import SolarCarModel, Params
from mpc_solarcar.route_utils import average_profile, interpolate_profile
from mpc_solarcar.schedule_utils import DriveSchedule
from mpc_solarcar.signal_utils import SmoothRateLimiter
from mpc_solarcar.solar_profile import get_path, get_section, load_profile as load_workflow_profile
from mpc_solarcar.upper_cost import (
    active_upper_cost_terms,
    load_upper_cost_config,
    quad_penalty,
    upper_stage_cost,
    upper_terminal_cost,
)
from mpc_solarcar.upper_horizon import build_upper_distance_horizon, plan_segment_index
from mpc_solarcar.upper_policy import (
    absolute_control_distances,
    shift_upper_policy_warm_start,
)
from mpc_solarcar.upper_solver import hybrid_bounded_minimize


DISTANCE_EPS_KM = 1.0e-6


def load_yaml(path):
    if not path:
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def sim_log(message: str):
    print(f"[solar_sim] {message}", flush=True)


def select_optimized_vector(res, x0, *, label: str):
    x0_arr = np.asarray(x0, dtype=float)
    if res is None:
        sim_log(f"{label} fallback: optimizer returned no result; using the initial guess.")
        return x0_arr
    success = bool(getattr(res, 'success', False))
    status = getattr(res, 'status', None)
    message = str(getattr(res, 'message', '') or '').strip()
    raw_x = getattr(res, 'x', None)
    if raw_x is None:
        sim_log(
            f"{label} fallback: optimizer produced no candidate "
            f"(success={success} status={status} message={message!r}); using the initial guess."
        )
        return x0_arr
    try:
        x_arr = np.asarray(raw_x, dtype=float)
    except Exception:
        sim_log(
            f"{label} fallback: optimizer candidate could not be converted to float "
            f"(success={success} status={status} message={message!r}); using the initial guess."
        )
        return x0_arr
    if x_arr.shape != x0_arr.shape or not np.all(np.isfinite(x_arr)):
        sim_log(
            f"{label} fallback: optimizer candidate was non-finite or mismatched "
            f"(success={success} status={status} message={message!r}); using the initial guess."
        )
        return x0_arr
    if not success:
        sim_log(
            f"{label} fallback: optimizer reported failure "
            f"(status={status} message={message!r}); using the initial guess."
        )
        return x0_arr
    return x_arr


def limit_step_duration_to_distance(step_sec: float, speed_kmh: float, s0_km: float, race_km: float | None) -> float:
    step_sec = max(0.0, float(step_sec))
    if race_km is None:
        return step_sec
    remaining_km = max(0.0, float(race_km) - float(s0_km))
    if remaining_km <= DISTANCE_EPS_KM:
        return 0.0
    speed_kmh = max(0.0, float(speed_kmh))
    if speed_kmh <= 1.0e-9:
        return step_sec
    max_step_sec = remaining_km * 3600.0 / speed_kmh
    return min(step_sec, max_step_sec)


def terminal_soc_predictions(upper_solve_log: list[dict]) -> tuple[float, float]:
    """Return initial full-horizon and latest nontrivial terminal-SoC predictions."""
    candidates = []
    for row in upper_solve_log:
        prediction = dict(row.get('selected_prediction', {}) or {})
        terminal_soc = float(prediction.get('terminal_soc', math.nan))
        if np.isfinite(terminal_soc):
            candidates.append((int(row.get('prediction_steps', 0) or 0), terminal_soc))
    if not candidates:
        return math.nan, math.nan
    initial_soc = candidates[0][1]
    nontrivial = [terminal_soc for steps, terminal_soc in candidates if steps > 1]
    latest_nontrivial_soc = nontrivial[-1] if nontrivial else candidates[-1][1]
    return float(initial_soc), float(latest_nontrivial_soc)


def advance_rate_limiter_to_distance_boundary(
    limiter,
    target_kmh: float,
    *,
    start_time_sec: float,
    step_sec: float,
    s0_km: float,
    distance_limit_km: float | None,
) -> tuple[float, float]:
    """Advance a limiter by the actual substep, including a short boundary remainder."""
    requested_dt = max(0.0, float(step_sec))
    if requested_dt <= 0.0:
        return float(limiter.value), 0.0

    initial_value = float(limiter.value)
    actual_dt = requested_dt
    speed_kmh = initial_value
    for _ in range(8):
        limiter.value = initial_value
        # The stored value is the state at the beginning of this substep.  Do
        # not let a stale limiter timestamp add time to a short boundary step.
        limiter.last_time = float(start_time_sec)
        speed_kmh = float(
            limiter.update(
                target_kmh,
                now=float(start_time_sec) + actual_dt,
            )
        )
        limited_dt = limit_step_duration_to_distance(
            requested_dt,
            speed_kmh,
            s0_km,
            distance_limit_km,
        )
        next_dt = max(0.0, float(limited_dt))
        if abs(next_dt - actual_dt) <= 1.0e-9:
            return speed_kmh, next_dt
        actual_dt = next_dt

    limiter.value = initial_value
    limiter.last_time = float(start_time_sec)
    speed_kmh = float(
        limiter.update(
            target_kmh,
            now=float(start_time_sec) + actual_dt,
        )
    )
    return speed_kmh, actual_dt


def snap_execution_stop_speed_kmh(
    speed_kmh: float,
    target_kmh: float,
    *,
    stop_requested: bool,
    deadband_kmh: float,
    quantize_step_kmh: float,
) -> tuple[float, bool]:
    """Remove the final quantized crawl once a stop command has nearly settled."""
    speed = max(0.0, float(speed_kmh))
    target = max(0.0, float(target_kmh))
    threshold = max(1.0e-6, float(deadband_kmh), float(quantize_step_kmh))
    if bool(stop_requested) and target <= 1.0e-9 and speed <= threshold + 1.0e-9:
        return 0.0, True
    return speed, False


def choose_integration_step_seconds(simulation_step_sec: float, weather_step_sec: float) -> float:
    simulation_step = float(max(simulation_step_sec, 1.0))
    weather_step = float(max(weather_step_sec, 1.0))
    return max(60.0, min(simulation_step, weather_step))


def choose_stationary_integration_step_seconds(
    simulation_step_sec: float,
    weather_step_sec: float,
    requested_step_sec: float = 60.0,
) -> float:
    """Use a fine state step after weather interpolation during long stops."""
    requested = max(1.0, float(requested_step_sec))
    simulation_step = max(1.0, float(simulation_step_sec))
    weather_step = max(1.0, float(weather_step_sec))
    return min(requested, simulation_step, weather_step)


def write_model_snapshot(detail_csv: str, parameters: dict, map_paths: dict) -> tuple[str, str]:
    """Write immutable model provenance once instead of repeating map paths at 1 Hz."""
    maps = {}
    for key, raw_path in sorted((map_paths or {}).items()):
        raw = str(raw_path or "")
        path = Path(raw)
        entry = {"path": raw, "exists": bool(path.is_file())}
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            entry["sha256"] = digest.hexdigest()
            entry["size_bytes"] = int(path.stat().st_size)
        else:
            entry["sha256"] = ""
            entry["size_bytes"] = 0
        maps[str(key)] = entry
    canonical = {
        "parameters": dict(sorted((parameters or {}).items())),
        "maps": maps,
    }
    snapshot_id = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()[:16]
    raw_base = str(detail_csv)
    if raw_base.lower().endswith(".gz"):
        raw_base = raw_base[:-3]
    if raw_base.lower().endswith(".csv"):
        raw_base = raw_base[:-4]
    output = raw_base + "_model_snapshot.yaml"
    payload = {
        "schema_version": 1,
        "model_snapshot_id": snapshot_id,
        "detail_csv": str(detail_csv),
        "parameters_repeated_in_detail_csv": True,
        "maps_referenced_by_snapshot_id": True,
        **canonical,
    }
    ensure_parent_dir(output)
    Path(output).write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    return snapshot_id, output


def get_workspace_revision(root_dir: Path) -> dict:
    info = {
        'git_available': False,
        'git_head': '',
        'git_branch': '',
        'git_dirty': None,
    }
    try:
        inside = subprocess.run(
            ['git', 'rev-parse', '--is-inside-work-tree'],
            cwd=root_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return info
    if inside.returncode != 0 or inside.stdout.strip().lower() != 'true':
        return info
    info['git_available'] = True
    try:
        head = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=root_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode == 0:
            info['git_head'] = head.stdout.strip()
        branch = subprocess.run(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            cwd=root_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if branch.returncode == 0:
            info['git_branch'] = branch.stdout.strip()
        dirty = subprocess.run(
            ['git', 'status', '--short'],
            cwd=root_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if dirty.returncode == 0:
            info['git_dirty'] = bool(dirty.stdout.strip())
    except Exception:
        return info
    return info


def timestamp_ns(value) -> int:
    return int(pd.Timestamp(value).value)


def load_stops(path):
    cfg = load_yaml(path)
    raw_stops = cfg.get('stops', []) if isinstance(cfg, dict) else []
    stops = []
    for item in raw_stops or []:
        if isinstance(item, dict):
            try:
                s_km = float(item.get('s_km', item.get('dist_km', 0.0)))
            except Exception:
                continue
            try:
                dwell_sec = float(item.get('dwell_sec', item.get('duration_sec', 1800.0)))
            except Exception:
                dwell_sec = 1800.0
            stops.append({
                's_km': s_km,
                'dwell_sec': max(0.0, dwell_sec),
                'label': str(item.get('label', item.get('name', '')) or ''),
                'window_open_utc': str(item.get('window_open_utc', '') or ''),
                'window_close_utc': str(item.get('window_close_utc', '') or ''),
            })
        else:
            try:
                s_km = float(item)
            except Exception:
                continue
            stops.append({'s_km': s_km, 'dwell_sec': 1800.0, 'label': ''})
    return stops


def load_profile(path):
    if not path:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None

def forecast_distance_column(df: pd.DataFrame) -> str:
    if not isinstance(df, pd.DataFrame):
        return ''
    if 's_km' in df.columns:
        return 's_km'
    if 'route_progress_km' in df.columns:
        return 'route_progress_km'
    return ''


def load_forecast_dataframe(path: str, tzname: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if 'time' not in df.columns:
        return df
    t = pd.to_datetime(df['time'], format='mixed', errors='coerce')
    tzname = str(tzname or 'UTC')
    if t.dt.tz is None:
        if tzname.upper() == 'UTC':
            t = t.dt.tz_localize('UTC')
        else:
            t = t.dt.tz_localize(ZoneInfo(tzname), ambiguous='NaT', nonexistent='NaT').dt.tz_convert('UTC')
    else:
        t = t.dt.tz_convert('UTC')
    df = df.copy()
    df['time'] = t
    dist_col = forecast_distance_column(df)
    sort_cols = ['time'] + ([dist_col] if dist_col else [])
    dedup_cols = ['time'] + ([dist_col] if dist_col else [])
    df = (
        df.loc[df['time'].notna()]
        .sort_values(sort_cols)
        .drop_duplicates(subset=dedup_cols, keep='last')
        .reset_index(drop=True)
    )
    return df


def merge_forecast_dataframes(primary: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    if primary is None or len(primary) == 0:
        return fallback.copy() if fallback is not None else pd.DataFrame()
    if fallback is None or len(fallback) == 0:
        return primary.copy()
    if 'time' not in primary.columns or 'time' not in fallback.columns:
        return primary.copy()
    primary_idx = primary.set_index('time')
    fallback_idx = fallback.set_index('time')
    merged = primary_idx.combine_first(fallback_idx).sort_index().reset_index()
    return merged


def build_forecast_grid_payload(df: pd.DataFrame) -> dict | None:
    dist_col = forecast_distance_column(df)
    if not dist_col or 'time' not in df.columns:
        return None
    work = df.copy()
    work[dist_col] = pd.to_numeric(work[dist_col], errors='coerce')
    work = work.dropna(subset=['time', dist_col]).sort_values(['time', dist_col])
    if work.empty:
        return None
    time_index = pd.Index(work['time'].drop_duplicates().sort_values())
    s_grid = np.array(sorted(work[dist_col].dropna().unique()), dtype=float)
    if len(time_index) < 2 or len(s_grid) < 2:
        return None
    if len(work) <= max(len(time_index), len(s_grid)):
        return None
    work = work.drop_duplicates(subset=['time', dist_col], keep='last')
    matrices = {}
    for col in (
        'GHI',
        'DNI',
        'DHI',
        'POA_drive',
        'POA_stop_ideal',
        'Tamb_C',
        'Tcell_C',
        'Tcell_drive_C',
        'Tcell_stop_ideal_C',
        'headwind_ms',
    ):
        if col not in work.columns:
            continue
        pivot = (
            work.pivot(index='time', columns=dist_col, values=col)
            .reindex(index=time_index, columns=s_grid)
            .apply(pd.to_numeric, errors='coerce')
            .interpolate(axis=0, limit_direction='both')
            .interpolate(axis=1, limit_direction='both')
            .ffill()
            .bfill()
            .ffill(axis=1)
            .bfill(axis=1)
        )
        matrices[col] = pivot.to_numpy(dtype=float)
    if not matrices:
        return None
    return {
        'dist_col': dist_col,
        'time_ns': np.array([timestamp_ns(value) for value in time_index], dtype=np.int64),
        's_grid': s_grid,
        'matrices': matrices,
    }


def interp_forecast_grid(payload: dict | None, col: str, t_utc: datetime, s_km: float | None, default: float) -> float:
    if not payload:
        return float(default)
    matrix = payload.get('matrices', {}).get(col)
    tg = payload.get('time_ns')
    sg = payload.get('s_grid')
    if matrix is None or tg is None or sg is None or len(tg) == 0 or len(sg) == 0:
        return float(default)
    t_ns = int(np.clip(timestamp_ns(t_utc), int(tg[0]), int(tg[-1])))
    s_val = float(s_km if s_km is not None else sg[0])
    s_val = float(np.clip(s_val, float(sg[0]), float(sg[-1])))

    i_hi = int(np.searchsorted(tg, t_ns, side='left'))
    if i_hi <= 0:
        i0 = i1 = 0
        wt = 0.0
    elif i_hi >= len(tg):
        i0 = i1 = len(tg) - 1
        wt = 0.0
    else:
        i0 = i_hi - 1
        i1 = i_hi
        denom_t = max(int(tg[i1]) - int(tg[i0]), 1)
        wt = float((t_ns - int(tg[i0])) / denom_t)

    j_hi = int(np.searchsorted(sg, s_val, side='left'))
    if j_hi <= 0:
        j0 = j1 = 0
        ws = 0.0
    elif j_hi >= len(sg):
        j0 = j1 = len(sg) - 1
        ws = 0.0
    else:
        j0 = j_hi - 1
        j1 = j_hi
        denom_s = max(float(sg[j1]) - float(sg[j0]), 1.0e-9)
        ws = float((s_val - float(sg[j0])) / denom_s)

    v00 = float(matrix[i0, j0])
    v01 = float(matrix[i0, j1])
    v10 = float(matrix[i1, j0])
    v11 = float(matrix[i1, j1])
    v0 = (1.0 - ws) * v00 + ws * v01
    v1 = (1.0 - ws) * v10 + ws * v11
    return float((1.0 - wt) * v0 + wt * v1)


def load_progress_reference_dataframe(path: str) -> pd.DataFrame | None:
    if not path:
        return None
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception:
        return None
    time_col = 'time_utc' if 'time_utc' in df.columns else ('time' if 'time' in df.columns else '')
    if not time_col or 's_km' not in df.columns:
        return None
    t = pd.to_datetime(df[time_col], format='mixed', utc=True, errors='coerce')
    out = pd.DataFrame({'time_utc': t, 's_km': pd.to_numeric(df['s_km'], errors='coerce')})
    if 'speed_kmh' in df.columns:
        out['speed_kmh'] = pd.to_numeric(df['speed_kmh'], errors='coerce')
    out = out.dropna(subset=['time_utc', 's_km']).sort_values('time_utc').drop_duplicates(subset=['time_utc'], keep='last')
    if out.empty:
        return None
    return out.reset_index(drop=True)


def ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


class DetailCsvStream:
    """Write the 1 Hz execution trace without retaining the full race in RAM."""

    def __init__(self, path):
        self.path = str(path)
        self._file = None
        self._writer = None
        self.fieldnames = []
        self.row_count = 0

    def write(self, row):
        if self._writer is None:
            ensure_parent_dir(self.path)
            self.fieldnames = list(row.keys())
            opener = gzip.open if self.path.lower().endswith('.gz') else open
            self._file = opener(self.path, 'wt' if opener is gzip.open else 'w', encoding='utf-8', newline='')
            self._writer = csv.DictWriter(self._file, fieldnames=self.fieldnames, extrasaction='ignore')
            self._writer.writeheader()
        self._writer.writerow(row)
        self.row_count += 1

    def close(self):
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _deep_copy_cfg(cfg):
    return copy.deepcopy(cfg) if isinstance(cfg, dict) else {}


def _set_nested(cfg, dotted_key: str, value):
    parts = [part for part in str(dotted_key).split('.') if part]
    if not parts:
        raise ValueError('override key is empty')
    cur = cfg
    for part in parts[:-1]:
        next_val = cur.get(part)
        if not isinstance(next_val, dict):
            next_val = {}
            cur[part] = next_val
        cur = next_val
    cur[parts[-1]] = value


def apply_overrides(cfg, overrides):
    cfg = _deep_copy_cfg(cfg)
    applied = []
    for raw in overrides or []:
        item = str(raw).strip()
        if not item:
            continue
        if '=' not in item:
            raise ValueError(f'Invalid override: {item}')
        key, raw_value = item.split('=', 1)
        key = key.strip()
        value = yaml.safe_load(raw_value)
        _set_nested(cfg, key, value)
        applied.append({'key': key, 'value': value})
    return cfg, applied


def build_config_tag(profile_path: str, profile_cfg: dict, overrides=None) -> str:
    payload = {
        'profile_cfg': profile_cfg if isinstance(profile_cfg, dict) else {},
        'overrides': overrides or [],
    }
    canonical = yaml.safe_dump(payload, sort_keys=True, allow_unicode=True)
    digest = hashlib.sha1(canonical.encode('utf-8')).hexdigest()[:8]
    try:
        mtime = datetime.fromtimestamp(os.path.getmtime(profile_path), timezone.utc)
    except Exception:
        mtime = datetime.now(timezone.utc)
    stamp = mtime.strftime('%Y%m%d_%H%M%S')
    return f'{stamp}_{digest}'


def tag_output_path(path_value: str, tag: str, default_ext: str = '') -> str:
    raw = str(path_value or '').strip()
    if not raw or not tag:
        return raw
    if '{tag}' in raw:
        return raw.replace('{tag}', tag)
    stem, ext = os.path.splitext(raw)
    if not ext and default_ext:
        ext = default_ext
    return f'{stem}_{tag}{ext}'


def apply_profile_cfg_to_args(profile_path, profile_cfg, args, *, force_output_defaults=False):
    if not profile_cfg:
        return

    sim_cfg = get_section(profile_cfg, 'simulation')
    runtime_cfg = get_section(profile_cfg, 'runtime')
    logging_cfg = get_section(profile_cfg, 'logging')
    auto_version_outputs = bool(sim_cfg.get('auto_version_outputs', True))
    output_tag = build_config_tag(profile_path, profile_cfg, getattr(args, 'override', [])) if auto_version_outputs else ''

    args.params_yaml = profile_path
    args.profile_path_resolved = profile_path
    args.auto_version_outputs = auto_version_outputs
    args.output_tag = output_tag
    args.forecast_csv = get_path(profile_cfg, profile_path, 'forecast_csv', args.forecast_csv)
    args.forecast_fill_csv = get_path(profile_cfg, profile_path, 'forecast_fill_csv', getattr(args, 'forecast_fill_csv', ''))
    args.progress_reference_csv = get_path(profile_cfg, profile_path, 'progress_reference_csv', getattr(args, 'progress_reference_csv', ''))
    args.route_profile_csv = get_path(profile_cfg, profile_path, 'route_profile_csv', args.route_profile_csv)
    args.speed_profile_csv = get_path(profile_cfg, profile_path, 'speed_profile_csv', args.speed_profile_csv)
    args.stop_yaml = get_path(profile_cfg, profile_path, 'stop_yaml', args.stop_yaml)
    args.drive_schedule_yaml = get_path(profile_cfg, profile_path, 'drive_schedule_yaml', args.drive_schedule_yaml)
    args.drive_eff_map = get_path(profile_cfg, profile_path, 'drive_eff_map', args.drive_eff_map)
    args.regen_eff_map = get_path(profile_cfg, profile_path, 'regen_eff_map', args.regen_eff_map)
    args.rint_map = get_path(profile_cfg, profile_path, 'rint_map', args.rint_map)
    args.r1_map = get_path(profile_cfg, profile_path, 'r1_map', args.r1_map)
    args.tau_map = get_path(profile_cfg, profile_path, 'tau_map', args.tau_map)
    args.panel_eff_map = get_path(profile_cfg, profile_path, 'panel_eff_map', args.panel_eff_map)
    args.mppt_eff_map = get_path(profile_cfg, profile_path, 'mppt_eff_map', args.mppt_eff_map)
    args.ocv_soc_map = get_path(profile_cfg, profile_path, 'ocv_soc_map', args.ocv_soc_map)
    args.drive_map_eco = get_path(profile_cfg, profile_path, 'drive_map_eco', args.drive_map_eco)
    args.drive_map_power = get_path(profile_cfg, profile_path, 'drive_map_power', args.drive_map_power)
    args.regen_map_eco = get_path(profile_cfg, profile_path, 'regen_map_eco', args.regen_map_eco)
    args.regen_map_power = get_path(profile_cfg, profile_path, 'regen_map_power', args.regen_map_power)

    args.forecast_time_mode = str(sim_cfg.get('forecast_time_mode', runtime_cfg.get('forecast_time_mode', args.forecast_time_mode)))
    args.forecast_time_tz = str(runtime_cfg.get('forecast_time_tz', args.forecast_time_tz))
    args.dt = float(get_section(profile_cfg, 'mpc').get('dt', args.dt))
    args.horizon_steps = int(get_section(profile_cfg, 'mpc').get('horizon_steps', args.horizon_steps))
    args.soc0 = float(sim_cfg.get('soc0', args.soc0))
    args.Tb0 = float(sim_cfg.get('Tb0', args.Tb0))
    args.v0_kmh = float(sim_cfg.get('v0_kmh', args.v0_kmh))
    args.start_utc = str(sim_cfg.get('start_utc', args.start_utc or '') or '')
    args.forecast_start_time_utc = str(sim_cfg.get('forecast_start_time_utc', args.forecast_start_time_utc or '') or '')
    args.start_s_km = float(sim_cfg.get('start_s_km', args.start_s_km))
    args.energy_budget = bool(sim_cfg.get('energy_budget', args.energy_budget))
    args.solar_gain = float(get_section(profile_cfg, 'mpc').get('solar_gain', args.solar_gain))
    args.poa_gain_drive = float(get_section(profile_cfg, 'mpc').get('poa_gain_drive', args.poa_gain_drive))
    args.poa_gain_stop = float(get_section(profile_cfg, 'mpc').get('poa_gain_stop', args.poa_gain_stop))
    args.stop_tilt_fraction = float(
        np.clip(get_section(profile_cfg, 'mpc').get('stop_tilt_fraction', args.stop_tilt_fraction), 0.0, 1.0)
    )
    args.control_stop_tilt_fraction = float(
        np.clip(
            get_section(profile_cfg, 'mpc').get(
                'control_stop_tilt_fraction', args.control_stop_tilt_fraction
            ),
            0.0,
            1.0,
        )
    )
    mpc_cfg = get_section(profile_cfg, 'mpc')
    live_cfg = get_section(profile_cfg, 'live')
    command_bridge_cfg = live_cfg.get('command_bridge', {}) if isinstance(live_cfg.get('command_bridge', {}), dict) else {}
    exec_cfg = sim_cfg.get('execution_model', {}) if isinstance(sim_cfg.get('execution_model', {}), dict) else {}
    args.exec_model_enabled = bool(exec_cfg.get('enabled', args.exec_model_enabled))
    args.exec_inner_dt_sec = float(exec_cfg.get('inner_dt_sec', args.exec_inner_dt_sec))
    args.detail_rate_hz = float(sim_cfg.get('detail_rate_hz', args.detail_rate_hz))
    args.exec_tau_sec = float(
        exec_cfg.get(
            'tau_sec',
            command_bridge_cfg.get('filter_tau_sec', mpc_cfg.get('speed_meas_filter_tau_sec', args.exec_tau_sec)),
        )
    )
    args.exec_accel_limit_kmhps = float(
        exec_cfg.get(
            'accel_limit_kmhps',
            command_bridge_cfg.get('accel_limit_kmhps', mpc_cfg.get('lower_ref_accel_limit_kmhps', args.exec_accel_limit_kmhps)),
        )
    )
    args.exec_decel_limit_kmhps = float(
        exec_cfg.get(
            'decel_limit_kmhps',
            command_bridge_cfg.get('decel_limit_kmhps', mpc_cfg.get('lower_ref_decel_limit_kmhps', args.exec_decel_limit_kmhps)),
        )
    )
    args.exec_deadband_kmh = float(
        exec_cfg.get(
            'deadband_kmh',
            command_bridge_cfg.get('speed_deadband_kmh', mpc_cfg.get('lower_ref_deadband_kmh', args.exec_deadband_kmh)),
        )
    )
    args.exec_quantize_step_kmh = float(
        exec_cfg.get('quantize_step_kmh', command_bridge_cfg.get('speed_quantize_step_kmh', args.exec_quantize_step_kmh))
    )
    args.exec_reaction_delay_sec = float(exec_cfg.get('reaction_delay_sec', args.exec_reaction_delay_sec))

    output_dir = sim_cfg.get('output_dir', os.path.join('outputs', 'prerace'))
    output_prefix = str(sim_cfg.get('output_prefix', logging_cfg.get('file_prefix', 'solar_prerace')))
    if force_output_defaults or not args.out_csv or args.out_csv == 'solar_sim_log.csv':
        args.out_csv = tag_output_path(os.path.join(output_dir, f'{output_prefix}.csv'), output_tag, '.csv')
    if force_output_defaults or not args.out_detail_csv:
        detail_csv = str(sim_cfg.get('out_detail_csv', '') or '')
        args.out_detail_csv = (
            tag_output_path(detail_csv, output_tag, '.csv')
            if detail_csv else
            tag_output_path(os.path.join(output_dir, f'{output_prefix}_detail.csv'), output_tag, '.csv')
        )
    detail_compression = str(sim_cfg.get('detail_compression', '') or '').strip().lower()
    if detail_compression in ('gzip', 'gz') and not args.out_detail_csv.lower().endswith('.gz'):
        args.out_detail_csv += '.gz'
    if force_output_defaults or not args.out_plan_csv:
        plan_csv = str(sim_cfg.get('out_plan_csv', '') or '')
        args.out_plan_csv = (
            tag_output_path(plan_csv, output_tag, '.csv')
            if plan_csv else
            tag_output_path(os.path.join(output_dir, f'{output_prefix}_upper_plan.csv'), output_tag, '.csv')
        )
    if force_output_defaults or not args.report_html:
        report_html = str(sim_cfg.get('report_html', '') or '')
        args.report_html = (
            tag_output_path(report_html, output_tag, '.html')
            if report_html else
            tag_output_path(os.path.join(output_dir, f'{output_prefix}_report.html'), output_tag, '.html')
        )
    if force_output_defaults or not args.summary_json:
        summary_json = str(sim_cfg.get('summary_json', '') or '')
        args.summary_json = (
            tag_output_path(summary_json, output_tag, '.json')
            if summary_json else
            tag_output_path(os.path.join(output_dir, f'{output_prefix}_summary.json'), output_tag, '.json')
        )
    if force_output_defaults or not args.resolved_yaml:
        resolved_yaml = str(sim_cfg.get('resolved_yaml', '') or '')
        args.resolved_yaml = (
            tag_output_path(resolved_yaml, output_tag, '.yaml')
            if resolved_yaml else
            tag_output_path(os.path.join(output_dir, f'{output_prefix}_resolved.yaml'), output_tag, '.yaml')
        )
    latest_manifest_json = str(sim_cfg.get('latest_manifest_json', '') or '')
    if force_output_defaults or not getattr(args, 'latest_manifest_json', ''):
        args.latest_manifest_json = (
            os.path.normpath(latest_manifest_json)
            if latest_manifest_json else
            os.path.normpath(os.path.join(output_dir, 'latest_simulation_run.json'))
        )

    args.out_csv = os.path.normpath(args.out_csv)
    args.out_detail_csv = os.path.normpath(args.out_detail_csv) if args.out_detail_csv else ''
    args.out_plan_csv = os.path.normpath(args.out_plan_csv) if args.out_plan_csv else ''
    args.report_html = os.path.normpath(args.report_html) if args.report_html else ''
    args.summary_json = os.path.normpath(args.summary_json) if args.summary_json else ''
    args.resolved_yaml = os.path.normpath(args.resolved_yaml) if args.resolved_yaml else ''
    args.latest_manifest_json = os.path.normpath(args.latest_manifest_json) if args.latest_manifest_json else ''


def apply_profile_defaults(args):
    if not args.profile_yaml:
        return {}
    profile_path, profile_cfg = load_workflow_profile(args.profile_yaml)
    apply_profile_cfg_to_args(profile_path, profile_cfg, args)
    return profile_cfg


def resolve_config_path(profile_path, value):
    value = str(value or '').strip()
    if not value:
        return ''
    path = Path(value)
    if path.is_absolute():
        return str(path)
    profile_dir = Path(profile_path).resolve().parent if profile_path else ROOT
    candidate = (profile_dir / path).resolve()
    if candidate.exists():
        return str(candidate)
    return str((ROOT / path).resolve())


def evaluate_model_validation_gate(cfg, profile_path):
    identification = cfg.get('identification', {}) if isinstance(cfg, dict) else {}
    gate_cfg = identification.get('validation_gate', {}) if isinstance(identification, dict) else {}
    if not isinstance(gate_cfg, dict):
        gate_cfg = {}
    fit_summary_path = resolve_config_path(profile_path, identification.get('fit_summary_yaml', ''))
    terminal_path = resolve_config_path(profile_path, identification.get('terminal_consistency_yaml', ''))
    result = {
        'available': False,
        'fit_summary_yaml': fit_summary_path,
        'terminal_consistency_yaml': terminal_path,
        'gate_pass': False,
        'checks': {},
        'thresholds': {},
    }
    if not fit_summary_path or not Path(fit_summary_path).exists():
        result['reason'] = 'fit summary is not configured or does not exist'
        return result
    summary = load_yaml(fit_summary_path)
    metrics = summary.get('validation_metrics', {}) if isinstance(summary, dict) else {}
    thresholds = {
        'vehicle_power_rmse_max_w': float(gate_cfg.get('vehicle_power_rmse_max_w', 150.0)),
        'vehicle_voltage_rmse_max_v': float(gate_cfg.get('vehicle_voltage_rmse_max_v', 1.0)),
        'conditional_power_rmse_max_w': float(gate_cfg.get('conditional_power_rmse_max_w', 150.0)),
        'conditional_voltage_rmse_max_v': float(gate_cfg.get('conditional_voltage_rmse_max_v', 1.0)),
        'end_to_end_power_rmse_max_w': float(gate_cfg.get('end_to_end_power_rmse_max_w', 200.0)),
        'end_to_end_voltage_rmse_max_v': float(gate_cfg.get('end_to_end_voltage_rmse_max_v', 2.0)),
        'moving_pv_rmse_max_w': float(gate_cfg.get('moving_pv_rmse_max_w', 150.0)),
        'pv_lodo_moving_rmse_max_w': float(gate_cfg.get('pv_lodo_moving_rmse_max_w', 150.0)),
        'pv_lodo_deployed_stop_rmse_max_w': float(
            gate_cfg.get('pv_lodo_deployed_stop_rmse_max_w', 200.0)
        ),
        'power_residual_mean_120s_rmse_max_w': float(
            gate_cfg.get('power_residual_mean_120s_rmse_max_w', 150.0)
        ),
        'energy_error_25km_rmse_max_wh': float(gate_cfg.get('energy_error_25km_rmse_max_wh', 35.0)),
        'terminal_soc_evidence_spread_max': float(gate_cfg.get('terminal_soc_evidence_spread_max', 0.05)),
        'terminal_replay_soc_error_max': float(gate_cfg.get('terminal_replay_soc_error_max', 0.02)),
        'terminal_replay_voltage_error_max_v': float(
            gate_cfg.get('terminal_replay_voltage_error_max_v', 0.5)
        ),
        'vehicle_terminal_soc_error_max': float(gate_cfg.get('vehicle_terminal_soc_error_max', 0.02)),
        'vehicle_terminal_voltage_error_max_v': float(
            gate_cfg.get('vehicle_terminal_voltage_error_max_v', 0.5)
        ),
        'end_to_end_terminal_soc_error_max': float(
            gate_cfg.get('end_to_end_terminal_soc_error_max', 0.03)
        ),
        'end_to_end_terminal_voltage_error_max_v': float(
            gate_cfg.get('end_to_end_terminal_voltage_error_max_v', 1.0)
        ),
        'acceleration_validation_rmse_ratio_max': float(
            gate_cfg.get('acceleration_validation_rmse_ratio_max', 1.02)
        ),
        'acceleration_validation_min_samples': int(
            gate_cfg.get('acceleration_validation_min_samples', 100)
        ),
        'grade_validation_rmse_ratio_max': float(
            gate_cfg.get('grade_validation_rmse_ratio_max', 1.02)
        ),
        'grade_validation_min_samples': int(
            gate_cfg.get('grade_validation_min_samples', 100)
        ),
    }
    values = {
        'vehicle_power_rmse_w': float(metrics.get('power_rmse_clean_w', math.inf)),
        'vehicle_voltage_rmse_v': float(metrics.get('voltage_rmse_clean_v', math.inf)),
        'conditional_power_rmse_w': float(metrics.get('battery_conditional_power_rmse_clean_w', math.inf)),
        'conditional_voltage_rmse_v': float(metrics.get('battery_conditional_voltage_rmse_clean_v', math.inf)),
        'end_to_end_power_rmse_w': float(metrics.get('end_to_end_power_rmse_clean_w', math.inf)),
        'end_to_end_voltage_rmse_v': float(metrics.get('end_to_end_voltage_rmse_clean_v', math.inf)),
        'moving_pv_rmse_w': float(metrics.get('end_to_end_moving_pv_rmse_w', math.inf)),
        'pv_lodo_moving_rmse_w': float(metrics.get('pv_lodo_moving_rmse_w', math.inf)),
        'pv_lodo_deployed_stop_rmse_w': float(
            metrics.get('pv_lodo_deployed_stop_rmse_w', math.inf)
        ),
        'power_residual_mean_120s_rmse_w': float(
            metrics.get('end_to_end_power_residual_mean_120s_rmse_w', math.inf)
        ),
        'energy_error_25km_rmse_wh': float(metrics.get('end_to_end_energy_error_25km_rmse_wh', math.inf)),
    }
    terminal = load_yaml(terminal_path) if terminal_path and Path(terminal_path).exists() else {}
    spread = float(terminal.get('evidence_interval_max', math.inf)) - float(terminal.get('evidence_interval_min', -math.inf))
    values['terminal_soc_evidence_spread'] = spread
    terminal_anchor_role = str(
        ((summary.get('fit_plan', {}) or {}).get('terminal_anchor_role', 'unknown'))
    ).strip().lower()
    values['terminal_anchor_role'] = terminal_anchor_role
    values['terminal_replay_soc_error'] = abs(
        float(metrics.get('battery_conditional_retire_anchor_soc_error', math.inf))
    )
    terminal_voltage_observed = float(
        metrics.get('battery_conditional_retire_anchor_voltage_obs_v', math.nan)
    )
    terminal_voltage_predicted = float(
        metrics.get('battery_conditional_retire_anchor_voltage_pred_v', math.nan)
    )
    values['terminal_replay_voltage_error_v'] = abs(
        terminal_voltage_predicted - terminal_voltage_observed
    )
    for label, prefix in (('vehicle', ''), ('end_to_end', 'end_to_end_')):
        values[f'{label}_terminal_soc_error'] = abs(
            float(metrics.get(f'{prefix}retire_anchor_soc_error', math.inf))
        )
        observed = float(metrics.get(f'{prefix}retire_anchor_voltage_obs_v', math.nan))
        predicted = float(metrics.get(f'{prefix}retire_anchor_voltage_pred_v', math.nan))
        values[f'{label}_terminal_voltage_error_v'] = abs(predicted - observed)
    checks = {
        'vehicle_power_rmse': values['vehicle_power_rmse_w'] <= thresholds['vehicle_power_rmse_max_w'],
        'vehicle_voltage_rmse': values['vehicle_voltage_rmse_v'] <= thresholds['vehicle_voltage_rmse_max_v'],
        'conditional_power_rmse': values['conditional_power_rmse_w'] <= thresholds['conditional_power_rmse_max_w'],
        'conditional_voltage_rmse': values['conditional_voltage_rmse_v'] <= thresholds['conditional_voltage_rmse_max_v'],
        'end_to_end_power_rmse': values['end_to_end_power_rmse_w'] <= thresholds['end_to_end_power_rmse_max_w'],
        'end_to_end_voltage_rmse': values['end_to_end_voltage_rmse_v'] <= thresholds['end_to_end_voltage_rmse_max_v'],
        'moving_pv_rmse': values['moving_pv_rmse_w'] <= thresholds['moving_pv_rmse_max_w'],
        'pv_lodo_moving_rmse': (
            values['pv_lodo_moving_rmse_w'] <= thresholds['pv_lodo_moving_rmse_max_w']
        ),
        'pv_lodo_deployed_stop_rmse': (
            values['pv_lodo_deployed_stop_rmse_w']
            <= thresholds['pv_lodo_deployed_stop_rmse_max_w']
        ),
        'power_residual_mean_120s_rmse': (
            values['power_residual_mean_120s_rmse_w']
            <= thresholds['power_residual_mean_120s_rmse_max_w']
        ),
        'energy_error_25km_rmse': (
            values['energy_error_25km_rmse_wh'] <= thresholds['energy_error_25km_rmse_max_wh']
        ),
        'terminal_soc_evidence_spread': spread <= thresholds['terminal_soc_evidence_spread_max'],
        'terminal_replay_soc': (
            math.isfinite(values['terminal_replay_soc_error'])
            and values['terminal_replay_soc_error'] <= thresholds['terminal_replay_soc_error_max']
        ),
        'terminal_replay_voltage': (
            math.isfinite(values['terminal_replay_voltage_error_v'])
            and values['terminal_replay_voltage_error_v']
            <= thresholds['terminal_replay_voltage_error_max_v']
        ),
        'vehicle_terminal_soc': (
            math.isfinite(values['vehicle_terminal_soc_error'])
            and values['vehicle_terminal_soc_error'] <= thresholds['vehicle_terminal_soc_error_max']
        ),
        'vehicle_terminal_voltage': (
            math.isfinite(values['vehicle_terminal_voltage_error_v'])
            and values['vehicle_terminal_voltage_error_v']
            <= thresholds['vehicle_terminal_voltage_error_max_v']
        ),
        'end_to_end_terminal_soc': (
            math.isfinite(values['end_to_end_terminal_soc_error'])
            and values['end_to_end_terminal_soc_error']
            <= thresholds['end_to_end_terminal_soc_error_max']
        ),
        'end_to_end_terminal_voltage': (
            math.isfinite(values['end_to_end_terminal_voltage_error_v'])
            and values['end_to_end_terminal_voltage_error_v']
            <= thresholds['end_to_end_terminal_voltage_error_max_v']
        ),
        'terminal_high_precision_evidence': bool(
            terminal.get('high_precision_gate_pass', False)
        ),
        'terminal_anchor_role_operational': terminal_anchor_role in {
            'independent_consensus',
            'independent_measurement',
        },
    }
    terminal_anchor = dict(summary.get('terminal_anchor', {}) or {})
    if terminal_anchor:
        checks['terminal_local_anchor_quality'] = bool(
            terminal_anchor.get('quality_gate_pass', False)
        )
        checks['terminal_independent_cross_channel_consistency'] = bool(
            terminal_anchor.get('weak_channel_cross_consistency_gate_pass', False)
        )
    acceleration_fit = dict(
        ((summary.get('fit_plan', {}) or {}).get('acceleration_observation_fit', {}) or {})
    )
    if bool(acceleration_fit.get('enabled', False)):
        validation_count = int(acceleration_fit.get('validation_sample_count', 0) or 0)
        validation_ratio = float(acceleration_fit.get('validation_rmse_ratio', math.inf))
        values['acceleration_validation_sample_count'] = validation_count
        values['acceleration_validation_rmse_ratio'] = validation_ratio
        checks['acceleration_timestamp_holdout'] = bool(
            validation_count >= thresholds['acceleration_validation_min_samples']
            and math.isfinite(validation_ratio)
            and validation_ratio <= thresholds['acceleration_validation_rmse_ratio_max']
        )
    grade_fit = dict(
        ((summary.get('fit_plan', {}) or {}).get('grade_observation_fit', {}) or {})
    )
    if bool(grade_fit.get('enabled', False)):
        validation_count = int(grade_fit.get('validation_sample_count', 0) or 0)
        validation_ratio = float(grade_fit.get('validation_rmse_ratio', math.inf))
        values['grade_validation_sample_count'] = validation_count
        values['grade_validation_rmse_ratio'] = validation_ratio
        values['grade_observation_adopted'] = bool(grade_fit.get('adopted', False))
        checks['grade_observation_holdout'] = bool(
            validation_count >= thresholds['grade_validation_min_samples']
            and math.isfinite(validation_ratio)
            and validation_ratio <= thresholds['grade_validation_rmse_ratio_max']
        )
    result.update({
        'available': True,
        'values': values,
        'thresholds': thresholds,
        'checks': checks,
        'gate_pass': bool(all(checks.values())),
        'reason': 'all configured independent-validation limits passed' if all(checks.values()) else 'one or more independent-validation limits failed',
    })
    return result


def get_profile_val(df, s_km, field, default=0.0):
    if df is None or field not in df.columns:
        return float(default)
    val = float(interpolate_profile(df, s_km, field, default))
    if not math.isfinite(val):
        return float(default)
    return float(val)

def parse_utc_arg(raw_value: str):
    text = str(raw_value or '').strip()
    if not text:
        return None
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def resolve_forecast_mode(mode: str, df: pd.DataFrame) -> str:
    raw = str(mode or 'auto').strip().lower()
    has_time = ('time' in df.columns) and (not df['time'].isna().all())
    if raw == 'auto':
        return 'absolute' if has_time else 'relative'
    if raw not in ('absolute', 'relative', 'loop'):
        return 'relative'
    if raw == 'absolute' and not has_time:
        return 'relative'
    return raw


def forecast_row_index(df: pd.DataFrame, sim_t: datetime, *, dt_sec: float, mode: str, forecast_start_time: datetime) -> int:
    if len(df) == 0:
        return 0
    if mode == 'absolute' and 'time' in df.columns and not df['time'].isna().all():
        t_min = df['time'].iloc[0]
        t_max = df['time'].iloc[-1]
        if t_min <= sim_t <= t_max:
            idx = int(df['time'].searchsorted(pd.Timestamp(sim_t), side='right') - 1)
            return int(np.clip(idx, 0, len(df) - 1))
        mode = 'relative'

    elapsed = max(0.0, (sim_t - forecast_start_time).total_seconds())
    idx = int(elapsed / max(dt_sec, 1.0e-3))
    if mode == 'loop':
        return int(idx % len(df))
    return int(np.clip(idx, 0, len(df) - 1))


def format_metric(value, digits=3, default='--'):
    if value is None:
        return default
    try:
        fval = float(value)
        if math.isfinite(fval):
            return f'{fval:.{digits}f}'
    except Exception:
        pass
    return default


def decimate_xy(xs, ys, max_points=600):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(y))]
    if len(pts) <= max_points:
        return pts
    step = max(1, int(math.ceil(len(pts) / max_points)))
    reduced = pts[::step]
    if reduced[-1] != pts[-1]:
        reduced.append(pts[-1])
    return reduced


def build_svg_chart(xs, ys, *, color='#135d66', width=920, height=220, pad=26, label=''):
    pts = decimate_xy(xs, ys, max_points=700)
    if not pts:
        return '<div class="chart-empty">no data</div>'
    x_vals = [p[0] for p in pts]
    y_vals = [p[1] for p in pts]
    x_min = min(x_vals)
    x_max = max(x_vals)
    y_min = min(y_vals)
    y_max = max(y_vals)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        span = 1.0 if abs(y_max) < 1.0 else abs(y_max) * 0.1
        y_min -= span
        y_max += span
    inner_w = max(10.0, width - 2 * pad)
    inner_h = max(10.0, height - 2 * pad)
    coords = []
    for x_val, y_val in pts:
        sx = pad + (x_val - x_min) / (x_max - x_min) * inner_w
        sy = height - pad - (y_val - y_min) / (y_max - y_min) * inner_h
        coords.append(f'{sx:.2f},{sy:.2f}')
    polyline = ' '.join(coords)
    y_mid = 0.5 * (y_min + y_max)
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="{html.escape(label)}">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="18" ry="18" fill="#fffdf8" stroke="#d8d1c4" />'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#a9a293" stroke-width="1" />'
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#a9a293" stroke-width="1" />'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{polyline}" />'
        f'<text x="{pad}" y="18" font-size="12" fill="#50483f">{html.escape(label)}</text>'
        f'<text x="{width - pad}" y="18" text-anchor="end" font-size="11" fill="#6f665b">{format_metric(y_max, 2)}</text>'
        f'<text x="{width - pad}" y="{height - 8}" text-anchor="end" font-size="11" fill="#6f665b">{format_metric(x_max, 1)}</text>'
        f'<text x="{pad}" y="{height - 8}" font-size="11" fill="#6f665b">{format_metric(x_min, 1)}</text>'
        f'<text x="{width - pad}" y="{height / 2:.1f}" text-anchor="end" font-size="11" fill="#6f665b">{format_metric(y_mid, 2)}</text>'
        f'<text x="{width - pad}" y="{height - pad + 16}" text-anchor="end" font-size="11" fill="#6f665b">x</text>'
        '</svg>'
    )


def flatten_params_for_report(cfg):
    rows = []

    def visit(prefix, value):
        if isinstance(value, dict):
            for key, child in value.items():
                child_prefix = f'{prefix}.{key}' if prefix else str(key)
                visit(child_prefix, child)
            return
        if isinstance(value, list):
            return
        rows.append((prefix, value))

    if not isinstance(cfg, dict):
        return rows
    for section_name in ('simulation', 'model', 'mpc', 'runtime'):
        visit(section_name, cfg.get(section_name, {}))
    return rows


def write_simulation_report(path, summary, detail_df, params_rows):
    ensure_parent_dir(path)
    x_index = list(range(len(detail_df)))
    speed_exec_present = 'v_exec_kmh' in detail_df.columns
    speed_series = detail_df.get('v_exec_kmh', detail_df.get('v_cmd_kmh', pd.Series(dtype=float)))
    speed_svg = build_svg_chart(
        x_index,
        speed_series,
        color='#0f766e',
        label='speed exec [km/h]' if speed_exec_present else 'speed cmd [km/h]',
    )
    speed_cmd_svg = ''
    if speed_exec_present:
        speed_cmd_svg = build_svg_chart(
            x_index,
            detail_df.get('v_cmd_kmh', pd.Series(dtype=float)),
            color='#475569',
            label='speed cmd [km/h]',
        )
    soc_svg = build_svg_chart(x_index, detail_df.get('soc', pd.Series(dtype=float)), color='#b45309', label='soc [-]')
    pack_svg = build_svg_chart(x_index, detail_df.get('P_pack', pd.Series(dtype=float)), color='#b91c1c', label='pack power [W]')
    solar_svg = build_svg_chart(x_index, detail_df.get('P_pv', pd.Series(dtype=float)), color='#2563eb', label='pv power [W]')
    wind_svg = build_svg_chart(x_index, detail_df.get('headwind_ms', pd.Series(dtype=float)), color='#7c3aed', label='headwind [m/s]')
    slope_svg = build_svg_chart(x_index, detail_df.get('slope_pct', pd.Series(dtype=float)), color='#57534e', label='slope [%]')

    summary_cards = [
        ('Finish reached', 'yes' if summary.get('finish_reached') else 'no'),
        ('Final distance [km]', format_metric(summary.get('final_distance_km'), 1)),
        ('Race progress [%]', format_metric(summary.get('race_progress_pct'), 1)),
        ('Final SoC [-]', format_metric(summary.get('final_soc'), 3)),
        ('Min SoC [-]', format_metric(summary.get('min_soc'), 3)),
        ('Avg speed [km/h]', format_metric(summary.get('avg_speed_kmh'), 1)),
        ('Elapsed [h]', format_metric(summary.get('elapsed_hours'), 2)),
        ('Exec model', 'on' if summary.get('execution_model_enabled') else 'off'),
        ('Mean |v_cmd-v_exec| [km/h]', format_metric(summary.get('mean_tracking_error_kmh'), 2)),
        ('P95 |v_cmd-v_exec| [km/h]', format_metric(summary.get('p95_tracking_error_kmh'), 2)),
        ('Forecast mode', str(summary.get('forecast_mode', '--'))),
        ('Overrides', str(summary.get('override_count', 0))),
    ]
    overrides_html = ''.join(
        f'<tr><td>{html.escape(str(item.get("key")))}</td><td><code>{html.escape(json.dumps(item.get("value"), ensure_ascii=False))}</code></td></tr>'
        for item in summary.get('overrides', [])
    ) or '<tr><td colspan="2">none</td></tr>'
    params_html = ''.join(
        f'<tr><td>{html.escape(str(key))}</td><td>{html.escape(str(value))}</td></tr>'
        for key, value in params_rows
    )
    cards_html = ''.join(
        f'<div class="metric"><div class="metric-label">{html.escape(label)}</div><div class="metric-value">{html.escape(str(value))}</div></div>'
        for label, value in summary_cards
    )
    charts = [speed_svg]
    if speed_cmd_svg:
        charts.append(speed_cmd_svg)
    charts.extend([soc_svg, pack_svg, solar_svg, wind_svg, slope_svg])
    charts_html = ''.join(charts)
    warning_text = html.escape(str(summary.get('warning', '')))
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Solar Simulation Report</title>
  <style>
    body {{ margin: 0; font-family: "Segoe UI", sans-serif; background: #f5efe3; color: #1f2933; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
    .hero {{ background: linear-gradient(135deg, #fffaf0, #efe6d2); border: 1px solid #d9cfbd; border-radius: 24px; padding: 22px; }}
    h1, h2 {{ margin: 0 0 12px; }}
    p {{ margin: 8px 0; }}
    .muted {{ color: #625a4e; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 18px; }}
    .metric {{ background: #fffdf8; border: 1px solid #ddd2be; border-radius: 18px; padding: 14px; }}
    .metric-label {{ font-size: 12px; color: #6f665b; text-transform: uppercase; letter-spacing: 0.06em; }}
    .metric-value {{ margin-top: 6px; font-size: 24px; font-weight: 700; }}
    .section {{ margin-top: 20px; background: #fffaf2; border: 1px solid #ddd2be; border-radius: 24px; padding: 18px; }}
    .charts {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border-bottom: 1px solid #e6ddcf; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ font-size: 12px; color: #6f665b; text-transform: uppercase; letter-spacing: 0.06em; }}
    code {{ font-family: Consolas, monospace; font-size: 12px; }}
    .warning {{ margin-top: 10px; padding: 12px; border-radius: 14px; background: #fff0e1; color: #8a3b12; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>Solar Simulation Report</h1>
      <p class="muted">profile: {html.escape(str(summary.get('profile_name', '--')))} | generated: {html.escape(str(summary.get('generated_at_utc', '--')))}</p>
      <p class="muted">csv: {html.escape(str(summary.get('out_csv', '--')))} | detail: {html.escape(str(summary.get('detail_csv', '--')))}</p>
      {f'<div class="warning">{warning_text}</div>' if warning_text else ''}
      <div class="grid">{cards_html}</div>
    </div>

    <div class="section">
      <h2>Key Charts</h2>
      <div class="charts">
        {charts_html}
      </div>
    </div>

    <div class="section">
      <h2>Overrides</h2>
      <table>
        <thead><tr><th>key</th><th>value</th></tr></thead>
        <tbody>{overrides_html}</tbody>
      </table>
    </div>

    <div class="section">
      <h2>Resolved Parameters</h2>
      <table>
        <thead><tr><th>parameter</th><th>value</th></tr></thead>
        <tbody>{params_html}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html_text)

def mpc_solve(model, data, z0, Tb0, s0_km, v0_kmh, v_max_kmh, term_soc_min,
              w_dv, w_dv_limit, dv_max_kmhps, w_T, w_speed_limit, w_current, speed_profile,
              soc_target, soc_band, w_soc_target, w_soc_band, schedule, soc_day_end_max, w_soc_day_max,
              soc_finish_target, soc_finish_tol, w_soc_progress, w_soc_terminal, race_km,
              soc_day_end_target, soc_day_end_tol, w_soc_day_track):
    p = model.p
    Np = len(data)
    if Np <= 0:
        return v0_kmh

    v0_ms = v0_kmh / 3.6
    x0 = np.array([v0_ms] * Np, dtype=float)
    lb = np.zeros(Np, dtype=float)
    ub = np.ones(Np, dtype=float) * (v_max_kmh / 3.6)

    dv_max_msps = dv_max_kmhps / 3.6

    def quad_penalty(x, cap=1.0e3):
        if x <= 0.0:
            return 0.0
        if x > cap:
            x = cap
        return x * x

    def cost(v):
        z = float(z0)
        Tb = float(Tb0)
        s_km = float(s0_km)
        v_prev = float(v0_ms)
        J = 0.0
        for k in range(Np):
            d = data[k]
            v_k = float(v[k])
            inertial_power_w = 0.5 * p.m * (v_k * v_k - v_prev * v_prev) / max(p.dt, 1.0e-9)
            out = model.electrical_balance(
                v_k,
                d['slope_pct'],
                z,
                Tb,
                d['G_poa'],
                d['Tcell_C'],
                headwind_ms=d.get('headwind_ms', 0.0),
                inertial_power_w=inertial_power_w,
                ambient_temp_c=d.get('Tamb_C'),
                elevation_m=d.get('elevation_m', 0.0),
            )
            I = float(out['I'])
            V = float(out['V'])
            P_pack = float(out['P_pack'])
            loss_int = float(out['losses_int'])

            z_next = model.soc_step(
                z,
                P_pack,
                p.dt,
                current_a=I,
                Tbat_C=Tb,
            )
            Tb_next = Tb + (p.dt / 1800.0) * (d['Tamb_C'] - Tb) + (loss_int * p.dt) / 50000.0
            s_km = s_km + v_k * (p.dt / 1000.0)

            J += -1.0 * v_k * p.dt
            J += 30.0 * quad_penalty(term_soc_min - z_next)
            if schedule is not None and soc_day_end_target > 0.0 and 't_utc' in d:
                win = schedule.current_drive_window(d['t_utc'])
                if win is not None:
                    t_start, t_end = win
                    if t_end > t_start:
                        prog = (d['t_utc'] - t_start).total_seconds() / (t_end - t_start).total_seconds()
                        prog = max(0.0, min(1.0, prog))
                        soc_line = z0 + (soc_day_end_target - z0) * prog
                        if z_next > (soc_line + soc_day_end_tol):
                            J += w_soc_day_track * quad_penalty(z_next - (soc_line + soc_day_end_tol))
                        if z_next < (soc_line - soc_day_end_tol):
                            J += w_soc_day_track * quad_penalty((soc_line - soc_day_end_tol) - z_next)
            if schedule is not None and soc_day_end_max > 0.0 and 't_utc' in d:
                t_next = d['t_utc'] + timedelta(seconds=p.dt)
                if schedule.is_drive_time(d['t_utc']) and not schedule.is_drive_time(t_next):
                    J += w_soc_day_max * quad_penalty(z_next - soc_day_end_max)

            dv = (v_k - v_prev) / max(p.dt, 1.0e-3)
            if dv_max_msps > 0.0:
                J += w_dv_limit * quad_penalty(abs(dv) - dv_max_msps)

            vmax_local = v_max_kmh
            if speed_profile is not None:
                vmax_local = get_profile_val(speed_profile, s_km, 'v_max_kmh', v_max_kmh)
            if vmax_local < v_max_kmh:
                J += w_speed_limit * quad_penalty(v_k * 3.6 - vmax_local)

            J += 1e4 * quad_penalty(I - p.I_max)
            J += 1e4 * quad_penalty(p.I_chg_min - I)
            J += 1e4 * quad_penalty(p.V_min - V)
            J += 1e4 * quad_penalty(V - p.V_max)
            J += w_T * quad_penalty(Tb_next - p.T_max)
            J += w_T * quad_penalty(p.T_min - Tb_next)
            J += 1e4 * quad_penalty(p.soc_min - z_next)
            J += 1e4 * quad_penalty(z_next - p.soc_max)

            z, Tb = z_next, Tb_next
            v_prev = v_k
        J += 1e4 * quad_penalty(term_soc_min - z)
        if soc_finish_target > 0.0:
            J += w_soc_terminal * quad_penalty(z - (soc_finish_target + soc_finish_tol))
        return J

    from scipy.optimize import minimize
    bounds = list(zip(lb, ub))
    res = minimize(cost, x0, method='L-BFGS-B', bounds=bounds, options=dict(maxiter=150))
    x_best = select_optimized_vector(res, x0, label='lower solve')
    v0_kmh = float(x_best[0]) * 3.6
    return float(np.clip(v0_kmh, 0.0, v_max_kmh))


def soc_guard_speed(model, v_kmh, z, Tb, s_km, d0, route_profile, mode, soc_guard):
    mode = str(mode).lower()
    target = model.p.soc_min + soc_guard
    slope_pct = get_profile_val(route_profile, s_km, 'slope_pct', d0.get('slope_pct', 0.0))
    headwind_ms = d0.get('headwind_ms', 0.0)
    elevation_m = get_profile_val(route_profile, s_km, 'elev_m', d0.get('elevation_m', 0.0))

    def z_next_for(v_kmh_local):
        out = model.electrical_balance(
            v_kmh_local / 3.6, slope_pct, z, Tb, d0['G_poa'], d0['Tcell_C'],
            headwind_ms=headwind_ms, ambient_temp_c=d0.get('Tamb_C'), elevation_m=elevation_m,
        )
        P_pack = float(out['P_pack'])
        return model.soc_step(
            z,
            P_pack,
            model.p.dt,
            current_a=float(out['I']),
            Tbat_C=Tb,
        )

    if z <= target:
        if mode == 'stop':
            return 0.0
        if mode != 'pv_only':
            return v_kmh
        lo = 0.0
        hi = max(0.0, float(v_kmh))
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if z_next_for(mid) < z:
                hi = mid
            else:
                lo = mid
        return float(lo)

    if z_next_for(v_kmh) >= target:
        return v_kmh
    lo = 0.0
    hi = max(0.0, float(v_kmh))
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if z_next_for(mid) < target:
            hi = mid
        else:
            lo = mid
    return float(lo)


def soc_day_guard_speed(model, v_kmh, z, Tb, s_km, d0, route_profile, target_soc, tol):
    if target_soc <= 0.0:
        return v_kmh
    slope_pct = get_profile_val(route_profile, s_km, 'slope_pct', d0.get('slope_pct', 0.0))
    headwind_ms = d0.get('headwind_ms', 0.0)
    elevation_m = get_profile_val(route_profile, s_km, 'elev_m', d0.get('elevation_m', 0.0))

    def z_next_for(v_kmh_local):
        out = model.electrical_balance(
            v_kmh_local / 3.6, slope_pct, z, Tb, d0['G_poa'], d0['Tcell_C'],
            headwind_ms=headwind_ms, ambient_temp_c=d0.get('Tamb_C'), elevation_m=elevation_m,
        )
        P_pack = float(out['P_pack'])
        return model.soc_step(
            z,
            P_pack,
            model.p.dt,
            current_a=float(out['I']),
            Tbat_C=Tb,
        )

    if z_next_for(v_kmh) >= (target_soc - tol):
        return v_kmh
    lo = 0.0
    hi = max(0.0, float(v_kmh))
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if z_next_for(mid) < (target_soc - tol):
            hi = mid
        else:
            lo = mid
    return float(lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile_yaml', default='')
    ap.add_argument('--forecast_csv', default='')
    ap.add_argument('--forecast_fill_csv', default='')
    ap.add_argument('--progress_reference_csv', default='')
    ap.add_argument('--forecast_time_mode', default='auto')
    ap.add_argument('--forecast_time_tz', default='UTC')
    ap.add_argument('--route_profile_csv', default='')
    ap.add_argument('--speed_profile_csv', required=False, default='')
    ap.add_argument('--params_yaml', default='')
    ap.add_argument('--stop_yaml', default='')
    ap.add_argument('--drive_schedule_yaml', required=False, default='')
    ap.add_argument('--panel_eff_map', default='')
    ap.add_argument('--mppt_eff_map', default='')
    ap.add_argument('--ocv_soc_map', default='')
    ap.add_argument('--drive_eff_map', default='')
    ap.add_argument('--regen_eff_map', default='')
    ap.add_argument('--rint_map', default='')
    ap.add_argument('--r1_map', default='')
    ap.add_argument('--tau_map', default='')
    ap.add_argument('--drive_map_eco', default='')
    ap.add_argument('--drive_map_power', default='')
    ap.add_argument('--regen_map_eco', default='')
    ap.add_argument('--regen_map_power', default='')
    ap.add_argument('--dt', type=float, default=600.0)
    ap.add_argument('--horizon_steps', type=int, default=9)
    ap.add_argument('--soc0', type=float, default=0.99)
    ap.add_argument('--Tb0', type=float, default=30.0)
    ap.add_argument('--v0_kmh', type=float, default=40.0)
    ap.add_argument('--start_utc', default='')
    ap.add_argument('--forecast_start_time_utc', default='')
    ap.add_argument('--start_index', type=int, default=-1)
    ap.add_argument('--start_s_km', type=float, default=-1.0)
    ap.add_argument('--resume_csv', default='')
    ap.add_argument('--resume_s_km', type=float, default=-1.0)
    ap.add_argument('--out_csv', default='solar_sim_log.csv')
    ap.add_argument('--out_detail_csv', default='')
    ap.add_argument('--report_html', default='')
    ap.add_argument('--summary_json', default='')
    ap.add_argument('--resolved_yaml', default='')
    ap.add_argument('--latest_manifest_json', default='')
    ap.add_argument('--override', action='append', default=[])
    ap.add_argument('--soc_guard_margin', type=float, default=0.01)
    ap.add_argument('--soc_guard_mode', default='stop')
    ap.add_argument('--solar_gain', type=float, default=1.0)
    ap.add_argument('--poa_gain_drive', type=float, default=1.0)
    ap.add_argument('--poa_gain_stop', type=float, default=1.0)
    ap.add_argument('--stop_tilt_fraction', type=float, default=0.0)
    ap.add_argument('--control_stop_tilt_fraction', type=float, default=0.0)
    ap.add_argument('--energy_budget', action='store_true')
    ap.add_argument('--exec_model_enabled', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--exec_inner_dt_sec', type=float, default=1.0)
    ap.add_argument('--detail_rate_hz', type=float, default=1.0)
    ap.add_argument('--exec_tau_sec', type=float, default=1.0)
    ap.add_argument('--exec_accel_limit_kmhps', type=float, default=1.5)
    ap.add_argument('--exec_decel_limit_kmhps', type=float, default=4.0)
    ap.add_argument('--exec_deadband_kmh', type=float, default=0.0)
    ap.add_argument('--exec_quantize_step_kmh', type=float, default=0.0)
    ap.add_argument('--exec_reaction_delay_sec', type=float, default=0.0)
    ap.add_argument('--upper_mode', default='time')
    ap.add_argument('--upper_ds_km', type=float, default=20.0)
    ap.add_argument('--upper_horizon_km', type=float, default=3000.0)
    ap.add_argument('--upper_max_steps', type=int, default=200)
    ap.add_argument('--upper_horizon_mode', default='fixed')
    ap.add_argument('--upper_adaptive_min_ds_km', type=float, default=10.0)
    ap.add_argument('--upper_adaptive_max_ds_km', type=float, default=200.0)
    ap.add_argument('--upper_adaptive_growth', type=float, default=1.18)
    ap.add_argument('--upper_replan_km', type=float, default=0.0)
    ap.add_argument('--upper_replan_sec', type=float, default=0.0)
    ap.add_argument('--upper_max_iter', type=int, default=120)
    ap.add_argument('--upper_global_search_enabled', type=int, default=1)
    ap.add_argument('--upper_global_search_mode', default='auto')
    ap.add_argument('--upper_cem_generations', type=int, default=4)
    ap.add_argument('--upper_cem_population', type=int, default=16)
    ap.add_argument('--upper_cem_elite', type=int, default=4)
    ap.add_argument('--upper_local_refine_topk', type=int, default=4)
    ap.add_argument('--upper_shgo_samples', type=int, default=256)
    ap.add_argument('--upper_shgo_iters', type=int, default=2)
    ap.add_argument('--upper_cert_grid_levels', type=int, default=0)
    ap.add_argument('--upper_cert_max_evaluations', type=int, default=250000)
    ap.add_argument(
        '--upper_cert_workers',
        type=int,
        default=0,
        help='Override finite-certificate workers when positive; zero uses the profile value.',
    )
    ap.add_argument('--upper_ctrl_km', type=float, default=0.0)
    ap.add_argument('--upper_vmin_kmh', type=float, default=1.0)
    ap.add_argument('--soc_target', type=float, default=0.5)
    ap.add_argument('--soc_band', type=float, default=0.1)
    ap.add_argument('--w_soc_target', type=float, default=2.0)
    ap.add_argument('--w_soc_band', type=float, default=50.0)
    ap.add_argument('--soc_day_end_max', type=float, default=-1.0)
    ap.add_argument('--w_soc_day_max', type=float, default=1.0e4)
    ap.add_argument('--soc_finish_target', type=float, default=-1.0)
    ap.add_argument('--soc_finish_tol', type=float, default=0.02)
    ap.add_argument('--w_soc_progress', type=float, default=1.0e5)
    ap.add_argument('--w_soc_terminal', type=float, default=1.0e5)
    ap.add_argument('--race_km', type=float, default=3035.5)
    ap.add_argument('--soc_day_end_target', type=float, default=-1.0)
    ap.add_argument('--soc_day_end_tol', type=float, default=0.03)
    ap.add_argument('--w_soc_day_track', type=float, default=5.0e4)
    ap.add_argument('--upper_day_end_soc_min', type=float, default=0.2)
    ap.add_argument('--out_plan_csv', default='')
    args = ap.parse_args()
    explicit_output_args = {
        'out_csv': args.out_csv,
        'out_detail_csv': args.out_detail_csv,
        'out_plan_csv': args.out_plan_csv,
        'report_html': args.report_html,
        'summary_json': args.summary_json,
        'resolved_yaml': args.resolved_yaml,
        'latest_manifest_json': args.latest_manifest_json,
    }

    profile_cfg = apply_profile_defaults(args)
    resolved_profile_cfg = _deep_copy_cfg(profile_cfg)
    applied_overrides = []
    if resolved_profile_cfg and args.override:
        resolved_profile_cfg, applied_overrides = apply_overrides(resolved_profile_cfg, args.override)
        profile_path, _ = load_workflow_profile(args.profile_yaml)
        apply_profile_cfg_to_args(profile_path, resolved_profile_cfg, args, force_output_defaults=True)
        for key, value in explicit_output_args.items():
            if value:
                setattr(args, key, value)

    if not args.params_yaml:
        raise ValueError('Either --profile_yaml or --params_yaml is required.')
    if not args.forecast_csv or not args.route_profile_csv or not args.stop_yaml:
        raise ValueError('forecast_csv, route_profile_csv, and stop_yaml must be provided.')

    tzname = str(args.forecast_time_tz or 'UTC')
    df = load_forecast_dataframe(args.forecast_csv, tzname)
    if args.forecast_fill_csv:
        try:
            df_fill = load_forecast_dataframe(args.forecast_fill_csv, tzname)
            before_rows = len(df)
            df = merge_forecast_dataframes(df, df_fill)
            sim_log(
                f"forecast fill applied: primary_rows={before_rows} fallback_rows={len(df_fill)} merged_rows={len(df)}"
            )
        except Exception as exc:
            sim_log(f"forecast fill skipped: {exc}")
    forecast_time_ns = None
    forecast_grid = build_forecast_grid_payload(df)
    forecast_native_dt_sec = float(args.dt)
    forecast_start_data_utc = None
    forecast_end_data_utc = None
    forecast_coverage_end_utc = None
    if forecast_grid is not None and len(forecast_grid.get('time_ns', [])) > 0:
        forecast_time_ns = np.array(forecast_grid['time_ns'], dtype=np.int64)
        forecast_start_data_utc = pd.Timestamp(forecast_time_ns[0], unit='ns', tz='UTC').to_pydatetime()
        forecast_end_data_utc = pd.Timestamp(forecast_time_ns[-1], unit='ns', tz='UTC').to_pydatetime()
        if len(forecast_time_ns) >= 2:
            diff_sec = np.diff(forecast_time_ns).astype(np.float64) / 1.0e9
            diff_sec = diff_sec[diff_sec > 0.0]
            if diff_sec.size > 0:
                forecast_native_dt_sec = float(np.median(diff_sec))
        forecast_coverage_end_utc = forecast_end_data_utc + timedelta(seconds=max(forecast_native_dt_sec, 1.0))
        sim_log(
            'forecast grid mode enabled: '
            f'time_samples={len(forecast_time_ns)} '
            f'distance_samples={len(forecast_grid.get("s_grid", []))}'
        )
    elif 'time' in df.columns and df['time'].notna().any():
        forecast_time_ns = np.array([timestamp_ns(value) for value in df['time']], dtype=np.int64)
        forecast_start_data_utc = df['time'].iloc[0].to_pydatetime()
        forecast_end_data_utc = df['time'].iloc[-1].to_pydatetime()
        if len(df) >= 2:
            diff_sec = np.diff(forecast_time_ns).astype(np.float64) / 1.0e9
            diff_sec = diff_sec[diff_sec > 0.0]
            if diff_sec.size > 0:
                forecast_native_dt_sec = float(np.median(diff_sec))
        forecast_coverage_end_utc = forecast_end_data_utc + timedelta(seconds=max(forecast_native_dt_sec, 1.0))
    forecast_mode = resolve_forecast_mode(args.forecast_time_mode, df)
    if forecast_mode != str(args.forecast_time_mode or 'auto').strip().lower():
        sim_log(f"forecast mode resolved: requested={args.forecast_time_mode} resolved={forecast_mode}")
    route_profile = load_profile(args.route_profile_csv)
    speed_profile = load_profile(args.speed_profile_csv)
    stops = load_stops(args.stop_yaml)
    schedule = DriveSchedule.from_yaml(args.drive_schedule_yaml) if args.drive_schedule_yaml else None
    progress_ref_df = load_progress_reference_dataframe(args.progress_reference_csv)
    progress_ref_time_ns = None
    if progress_ref_df is not None and not progress_ref_df.empty:
        progress_ref_time_ns = np.array([timestamp_ns(value) for value in progress_ref_df['time_utc']], dtype=np.int64)
    sim_log(f"loaded inputs: forecast_rows={len(df)} route={args.route_profile_csv}")

    cfg = resolved_profile_cfg if resolved_profile_cfg else load_yaml(args.params_yaml)
    initial_upper_policy_df = None
    initial_upper_policy_path = resolve_config_path(
        getattr(args, 'profile_path_resolved', args.params_yaml),
        cfg.get('paths', {}).get('initial_upper_policy_csv', ''),
    )
    if initial_upper_policy_path and Path(initial_upper_policy_path).exists():
        try:
            initial_upper_policy_df = pd.read_csv(initial_upper_policy_path)
            if not {'s_km', 'v_kmh'}.issubset(initial_upper_policy_df.columns):
                initial_upper_policy_df = None
            else:
                initial_upper_policy_df = initial_upper_policy_df.sort_values('s_km').drop_duplicates('s_km')
                sim_log(f'initial upper policy loaded: {initial_upper_policy_path}')
        except Exception as exc:
            initial_upper_policy_df = None
            sim_log(f'initial upper policy skipped: {exc}')
    model_cfg = cfg.get('model', cfg if isinstance(cfg, dict) else {})
    p = Params(dt=args.dt)
    for k, v in model_cfg.items():
        if hasattr(p, k):
            try:
                setattr(p, k, float(v))
            except Exception:
                setattr(p, k, v)
    ocv_map = args.ocv_soc_map
    if not ocv_map and isinstance(model_cfg, dict):
        ocv_map = model_cfg.get('ocv_soc_map', '')
    if ocv_map and not os.path.isabs(ocv_map):
        base_dir = os.path.dirname(args.drive_eff_map) if args.drive_eff_map else ''
        ocv_map = os.path.join(base_dir, ocv_map) if base_dir else ocv_map

    model = SolarCarModel(
        args.drive_eff_map,
        args.regen_eff_map,
        args.rint_map,
        params=p,
        panel_eff_map_path=args.panel_eff_map or None,
        mppt_eff_map_path=args.mppt_eff_map or None,
        drive_map_eco_path=args.drive_map_eco or None,
        drive_map_power_path=args.drive_map_power or None,
        regen_map_eco_path=args.regen_map_eco or None,
        regen_map_power_path=args.regen_map_power or None,
        ocv_soc_map_path=ocv_map or None,
        r1_map_path=args.r1_map or None,
        tau_map_path=args.tau_map or None,
    )
    if 'model' in cfg:
        mc = cfg.get('model', {})
        if isinstance(mc, dict):
            if 'drive_mode' in mc:
                model.drive_mode = str(mc.get('drive_mode'))
            if 'drive_mode_tau_margin' in mc:
                try:
                    model.drive_mode_tau_margin = float(mc.get('drive_mode_tau_margin'))
                except Exception:
                    pass

    v_max_kmh = float(cfg.get('mpc', {}).get('v_max_kmh', 110.0))
    term_soc_min = float(cfg.get('mpc', {}).get('terminal_soc_min', 0.1))
    w_dv = float(cfg.get('mpc', {}).get('w_dv', 0.05))
    w_dv_limit = float(cfg.get('mpc', {}).get('w_dv_limit', 2.0))
    dv_max_kmhps = float(cfg.get('mpc', {}).get('dv_max_kmhps', 5.0))
    w_T = float(cfg.get('mpc', {}).get('w_T', 5.0))
    w_speed_limit = float(cfg.get('mpc', {}).get('w_speed_limit', 50.0))
    w_current = float(cfg.get('mpc', {}).get('w_current', 0.02))
    soc_guard_margin = float(cfg.get('mpc', {}).get('soc_guard_margin', args.soc_guard_margin))
    soc_guard_mode = str(cfg.get('mpc', {}).get('soc_guard_mode', args.soc_guard_mode))
    stationary_prediction_step_sec = float(
        cfg.get('mpc', {}).get('stationary_prediction_step_sec', 60.0)
    )
    upper_mode = str(cfg.get('mpc', {}).get('upper_mode', args.upper_mode)).lower()
    execution_soc_trajectory_guard_enabled = bool(
        cfg.get('mpc', {}).get('execution_soc_trajectory_guard_enabled', False)
    )
    upper_ds_km = float(cfg.get('mpc', {}).get('upper_ds_km', args.upper_ds_km))
    upper_horizon_km = float(cfg.get('mpc', {}).get('upper_horizon_km', args.upper_horizon_km))
    upper_max_steps = int(cfg.get('mpc', {}).get('upper_max_steps', args.upper_max_steps))
    upper_horizon_mode = str(cfg.get('mpc', {}).get('upper_horizon_mode', args.upper_horizon_mode)).lower()
    upper_adaptive_min_ds_km = float(cfg.get('mpc', {}).get('upper_adaptive_min_ds_km', args.upper_adaptive_min_ds_km))
    upper_adaptive_max_ds_km = float(cfg.get('mpc', {}).get('upper_adaptive_max_ds_km', args.upper_adaptive_max_ds_km))
    upper_adaptive_growth = float(cfg.get('mpc', {}).get('upper_adaptive_growth', args.upper_adaptive_growth))
    upper_replan_km = float(cfg.get('mpc', {}).get('upper_replan_km', args.upper_replan_km))
    upper_replan_sec = float(cfg.get('mpc', {}).get('upper_replan_sec', args.upper_replan_sec))
    upper_replan_soc_delta = max(
        0.0, float(cfg.get('mpc', {}).get('upper_replan_soc_delta', 0.02))
    )
    upper_replan_tb_delta_c = max(
        0.0, float(cfg.get('mpc', {}).get('upper_replan_tb_delta_c', 5.0))
    )
    upper_replan_on_stop_transition = bool(
        cfg.get('mpc', {}).get('upper_replan_on_stop_transition', True)
    )
    upper_max_iter = int(cfg.get('mpc', {}).get('upper_max_iter', args.upper_max_iter))
    upper_global_search_enabled = bool(int(cfg.get('mpc', {}).get('upper_global_search_enabled', args.upper_global_search_enabled)))
    upper_global_search_mode = str(cfg.get('mpc', {}).get('upper_global_search_mode', args.upper_global_search_mode) or 'auto').strip().lower()
    upper_lock_initial_policy = bool(cfg.get('mpc', {}).get('upper_lock_initial_policy', False))
    upper_cem_generations = int(cfg.get('mpc', {}).get('upper_cem_generations', args.upper_cem_generations))
    upper_cem_population = int(cfg.get('mpc', {}).get('upper_cem_population', args.upper_cem_population))
    upper_cem_elite = int(cfg.get('mpc', {}).get('upper_cem_elite', args.upper_cem_elite))
    upper_local_refine_topk = int(cfg.get('mpc', {}).get('upper_local_refine_topk', args.upper_local_refine_topk))
    upper_shgo_samples = int(cfg.get('mpc', {}).get('upper_shgo_samples', args.upper_shgo_samples))
    upper_shgo_iters = int(cfg.get('mpc', {}).get('upper_shgo_iters', args.upper_shgo_iters))
    upper_cert_grid_levels = int(cfg.get('mpc', {}).get('upper_cert_grid_levels', args.upper_cert_grid_levels))
    upper_cert_grid_values = cfg.get('mpc', {}).get('upper_cert_grid_values_kmh', []) or []
    if not isinstance(upper_cert_grid_values, (list, tuple)):
        upper_cert_grid_values = []
    upper_cert_max_evaluations = int(cfg.get('mpc', {}).get('upper_cert_max_evaluations', args.upper_cert_max_evaluations))
    configured_cert_workers = int(cfg.get('mpc', {}).get('upper_cert_workers', 1))
    upper_cert_workers = int(args.upper_cert_workers) if int(args.upper_cert_workers) > 0 else configured_cert_workers
    upper_ctrl_km = float(cfg.get('mpc', {}).get('upper_ctrl_km', args.upper_ctrl_km))
    upper_vmin_kmh = float(cfg.get('mpc', {}).get('upper_vmin_kmh', args.upper_vmin_kmh))
    soc_target = float(cfg.get('mpc', {}).get('soc_target', args.soc_target))
    soc_band = float(cfg.get('mpc', {}).get('soc_band', args.soc_band))
    w_soc_target = float(cfg.get('mpc', {}).get('w_soc_target', args.w_soc_target))
    w_soc_band = float(cfg.get('mpc', {}).get('w_soc_band', args.w_soc_band))
    soc_day_end_max = float(cfg.get('mpc', {}).get('soc_day_end_max', args.soc_day_end_max))
    w_soc_day_max = float(cfg.get('mpc', {}).get('w_soc_day_max', args.w_soc_day_max))
    soc_finish_target = float(cfg.get('mpc', {}).get('soc_finish_target', args.soc_finish_target))
    soc_finish_tol = float(cfg.get('mpc', {}).get('soc_finish_tol', args.soc_finish_tol))
    w_soc_progress = float(cfg.get('mpc', {}).get('w_soc_progress', args.w_soc_progress))
    w_soc_terminal = float(cfg.get('mpc', {}).get('w_soc_terminal', args.w_soc_terminal))
    race_km = float(cfg.get('mpc', {}).get('race_km', args.race_km))
    soc_day_end_target = float(cfg.get('mpc', {}).get('soc_day_end_target', args.soc_day_end_target))
    soc_day_end_tol = float(cfg.get('mpc', {}).get('soc_day_end_tol', args.soc_day_end_tol))
    w_soc_day_track = float(cfg.get('mpc', {}).get('w_soc_day_track', args.w_soc_day_track))
    upper_day_end_soc_min = float(cfg.get('mpc', {}).get('upper_day_end_soc_min', args.upper_day_end_soc_min))
    ref_speed_cfg = cfg.get('mpc', {}).get('reference_speed_tracking', {}) if isinstance(cfg.get('mpc', {}).get('reference_speed_tracking', {}), dict) else {}
    ref_speed_tracking_enabled = bool(ref_speed_cfg.get('enabled', False))
    ref_speed_tracking_gain = float(ref_speed_cfg.get('speed_gain', 1.0))
    ref_speed_tracking_lag_gain = float(ref_speed_cfg.get('lag_gain_kmh_per_km', 0.0))
    ref_speed_tracking_lead_gain = float(ref_speed_cfg.get('lead_gain_kmh_per_km', 0.0))
    ref_speed_tracking_max_correction = float(ref_speed_cfg.get('max_correction_kmh', 20.0))
    ref_speed_tracking_lookahead_sec = float(ref_speed_cfg.get('lookahead_sec', max(args.dt, 300.0)))
    upper_cost_cfg = load_upper_cost_config(
        cfg.get('mpc', {}) if isinstance(cfg, dict) else {},
        legacy={
            'w_dv': w_dv,
            'w_dv_limit': w_dv_limit,
            'w_T': w_T,
            'w_speed_limit': w_speed_limit,
            'w_current': w_current,
            'w_soc_day_max': w_soc_day_max,
            'w_soc_day_track': w_soc_day_track,
            'w_soc_terminal': w_soc_terminal,
        },
    )
    if ref_speed_tracking_enabled and (progress_ref_df is None or progress_ref_df.empty):
        ref_speed_tracking_enabled = False
    soc0_raw = float(args.soc0)
    args.soc0 = float(np.clip(soc0_raw, p.soc_min, p.soc_max))
    if abs(args.soc0 - soc0_raw) > 1.0e-9:
        sim_log(f"simulation.soc0 clipped from {soc0_raw:.4f} to {args.soc0:.4f} to satisfy [{p.soc_min:.4f}, {p.soc_max:.4f}]")
    soc_target = float(np.clip(soc_target, p.soc_min, p.soc_max))
    sim_log(f"resolved config: upper_mode={upper_mode} race_km={race_km:.1f} schedule={'yes' if schedule is not None else 'no'}")
    sim_log(f"upper cost active terms: {','.join(sorted(active_upper_cost_terms(upper_cost_cfg).keys()))}")
    if ref_speed_tracking_enabled:
        sim_log("reference speed tracking enabled")
    soc_band = max(0.0, float(soc_band))
    if soc_day_end_max > 0.0:
        soc_day_end_max = float(np.clip(soc_day_end_max, p.soc_min, p.soc_max))
    if soc_finish_target > 0.0:
        soc_finish_target = float(np.clip(soc_finish_target, p.soc_min, p.soc_max))
    soc_finish_tol = max(0.0, float(soc_finish_tol))
    race_km = max(1.0e-3, float(race_km))
    if soc_day_end_target > 0.0:
        soc_day_end_target = float(np.clip(soc_day_end_target, p.soc_min, p.soc_max))
    soc_day_end_tol = max(0.0, float(soc_day_end_tol))

    # schedule / start time
    parsed_start_utc = parse_utc_arg(args.start_utc)
    if parsed_start_utc is not None:
        start_utc = parsed_start_utc
    else:
        if 'time' in df.columns and df['time'].notna().any():
            start_utc = df['time'].iloc[0].to_pydatetime()
        else:
            start_utc = datetime.now(timezone.utc)
    parsed_forecast_start_time = parse_utc_arg(args.forecast_start_time_utc)
    forecast_start_time = parsed_forecast_start_time if parsed_forecast_start_time is not None else start_utc
    if forecast_coverage_end_utc is None and len(df) > 0:
        forecast_coverage_end_utc = forecast_start_time + timedelta(seconds=len(df) * max(args.dt, 1.0))

    def integration_step_seconds():
        # Prediction must not integrate more coarsely than either the execution
        # state update or the available weather samples.  Using max() here made
        # hourly weather grids turn the planner into an hourly nonlinear state
        # integrator while execution still advanced every 10 minutes.
        return choose_integration_step_seconds(args.dt, forecast_native_dt_sec)

    def forecast_has_coverage(t_utc: datetime) -> bool:
        if len(df) == 0:
            return False
        if forecast_coverage_end_utc is not None and t_utc > forecast_coverage_end_utc:
            return False
        if forecast_mode == 'absolute' and forecast_start_data_utc is not None:
            return t_utc >= forecast_start_data_utc
        return t_utc >= forecast_start_time

    def integrate_drive_time_between(t_start_utc: datetime, t_end_utc: datetime) -> float:
        if t_end_utc <= t_start_utc:
            return 0.0
        if schedule is None:
            return (t_end_utc - t_start_utc).total_seconds()
        dt_sec = integration_step_seconds()
        total_sec = 0.0
        t_cursor = t_start_utc
        while t_cursor < t_end_utc:
            dt_local = min(dt_sec, max(0.0, (t_end_utc - t_cursor).total_seconds()))
            if dt_local <= 0.0:
                break
            if schedule.is_drive_time(t_cursor):
                total_sec += dt_local
            t_cursor += timedelta(seconds=dt_local)
        return total_sec

    def reference_value_at_time(t_utc: datetime, field: str) -> float | None:
        if progress_ref_df is None or progress_ref_time_ns is None or len(progress_ref_df) == 0:
            return None
        if field not in progress_ref_df.columns:
            return None
        ts_ns = timestamp_ns(t_utc)
        idx_hi = int(np.searchsorted(progress_ref_time_ns, ts_ns, side='left'))
        if idx_hi <= 0:
            return float(progress_ref_df[field].iloc[0])
        if idx_hi >= len(progress_ref_df):
            return float(progress_ref_df[field].iloc[-1])
        idx_lo = idx_hi - 1
        t0_ns = int(progress_ref_time_ns[idx_lo])
        t1_ns = int(progress_ref_time_ns[idx_hi])
        s0 = float(progress_ref_df[field].iloc[idx_lo])
        s1 = float(progress_ref_df[field].iloc[idx_hi])
        if t1_ns <= t0_ns:
            return s1
        alpha = float((ts_ns - t0_ns) / max(t1_ns - t0_ns, 1))
        alpha = max(0.0, min(1.0, alpha))
        return s0 + alpha * (s1 - s0)

    def reference_distance_at_time(t_utc: datetime) -> float | None:
        return reference_value_at_time(t_utc, 's_km')

    z = args.soc0
    Tb = args.Tb0
    s_km = 0.0
    v_cmd = args.v0_kmh
    v_exec = args.v0_kmh
    sim_t = start_utc

    # Resume from a previous log if requested
    if args.resume_csv:
        try:
            df_resume = pd.read_csv(args.resume_csv)
            if 's_km' in df_resume.columns:
                if args.resume_s_km >= 0.0:
                    idx = df_resume['s_km'].searchsorted(args.resume_s_km, side='left')
                    idx = int(min(max(idx, 0), len(df_resume) - 1))
                else:
                    idx = int(len(df_resume) - 1)
                row = df_resume.iloc[idx]
                if 'soc' in df_resume.columns:
                    z = float(row['soc'])
                if 'Tb_C' in df_resume.columns:
                    Tb = float(row['Tb_C'])
                if 'v_cmd_kmh' in df_resume.columns:
                    v_cmd = float(row['v_cmd_kmh'])
                if 'v_exec_kmh' in df_resume.columns:
                    v_exec = float(row['v_exec_kmh'])
                else:
                    v_exec = float(v_cmd)
                s_km = float(row['s_km'])
                if not args.start_utc and 'time_utc' in df_resume.columns:
                    try:
                        ts = str(row['time_utc'])
                        if ts.endswith('Z'):
                            ts = ts[:-1] + '+00:00'
                        parsed = datetime.fromisoformat(ts)
                        sim_t = (
                            parsed.replace(tzinfo=timezone.utc)
                            if parsed.tzinfo is None
                            else parsed.astimezone(timezone.utc)
                        )
                    except Exception:
                        pass
        except Exception:
            pass

    if args.start_s_km >= 0.0:
        s_km = float(args.start_s_km)

    def time_to_index(dt_utc):
        if 'time' not in df.columns or df['time'].isna().all():
            return 0
        t_series = df['time'].values
        lookup_utc = (
            dt_utc.replace(tzinfo=timezone.utc)
            if dt_utc.tzinfo is None
            else dt_utc.astimezone(timezone.utc)
        )
        lookup_naive = lookup_utc.replace(tzinfo=None)
        idx = int(np.searchsorted(t_series, np.datetime64(lookup_naive, 'ns')) - 1)
        return int(np.clip(idx, 0, len(df) - 1))

    if args.start_index >= 0:
        k = int(min(max(args.start_index, 0), len(df) - 1))
    else:
        k = time_to_index(sim_t)
    stop_queue = sorted(stops, key=lambda item: float(item.get('s_km', 0.0)))
    next_stop_idx = 0
    for i, stop_item in enumerate(stop_queue):
        if s_km < float(stop_item.get('s_km', 0.0)):
            next_stop_idx = i
            break
    else:
        next_stop_idx = len(stop_queue)
    stop_timer = 0.0

    log = []
    detail_log = []
    energy_power_keys = (
        'P_pv_raw', 'P_pv_unlimited', 'P_pv_limit_loss', 'P_pv', 'P_aux',
        'P_road_load', 'P_inertia', 'P_mech_wheel', 'P_dc_to_drv',
        'P_reg_to_dc', 'P_pack', 'losses_int', 'losses_rint', 'losses_line', 'losses_polarization',
    )
    cumulative_energy_wh = {key: 0.0 for key in energy_power_keys}
    detail_parameters = {
        f'param_{key}': value
        for key, value in vars(model.p).items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }
    detail_map_paths = {
        str(key): str(value)
        for key, value in (cfg.get('paths', {}) or {}).items()
        if 'map' in str(key).lower()
    }
    detail_map_paths.update({
        'map_drive_eff_map': str(args.drive_eff_map or ''),
        'map_regen_eff_map': str(args.regen_eff_map or ''),
        'map_rint_map': str(args.rint_map or ''),
        'map_r1_map': str(args.r1_map or ''),
        'map_tau_map': str(args.tau_map or ''),
        'map_panel_eff_map': str(args.panel_eff_map or ''),
        'map_mppt_eff_map': str(args.mppt_eff_map or ''),
        'map_drive_map_eco': str(args.drive_map_eco or ''),
        'map_drive_map_power': str(args.drive_map_power or ''),
        'map_regen_map_eco': str(args.regen_map_eco or ''),
        'map_regen_map_power': str(args.regen_map_power or ''),
        'map_ocv_soc_map': str(args.ocv_soc_map or ''),
    })
    detail_csv = args.out_detail_csv or args.out_csv.replace('.csv', '_detail.csv')
    model_snapshot_id, model_snapshot_yaml = write_model_snapshot(
        detail_csv,
        detail_parameters,
        detail_map_paths,
    )
    detail_static = dict(detail_parameters)
    detail_static['model_snapshot_id'] = model_snapshot_id
    detail_stream = DetailCsvStream(detail_csv)
    detail_tracking_errors = []
    detail_min_soc = float(z)
    lower_command_index = 0
    soc_guard_intervention_rows = 0
    soc_guard_intervention_sec = 0.0
    try:
        detail_local_tz = ZoneInfo(str(args.forecast_time_tz or 'UTC'))
    except Exception:
        detail_local_tz = ZoneInfo('UTC')
    plan_log = []
    upper_solve_log = []
    plan_segments = None
    plan_s0_km = float(s_km)
    last_plan_s_km = float(s_km)
    last_plan_time = sim_t
    last_plan_soc = float(z)
    last_plan_tb_c = float(Tb)
    last_plan_control_stop = False
    last_upper_ctrl = None
    last_upper_ctrl_s_km = None
    plan_id = 0
    day_start_soc = None
    day_start_time = None
    prev_drive = False
    soc_start_global = float(z)
    coverage_end_for_progress = forecast_coverage_end_utc if forecast_coverage_end_utc is not None else (start_utc + timedelta(seconds=max(args.dt, 1.0)))
    total_drive_sec = integrate_drive_time_between(start_utc, coverage_end_for_progress)
    if total_drive_sec <= 0.0:
        total_drive_sec = max((coverage_end_for_progress - start_utc).total_seconds(), 1.0)
    drive_time_elapsed = 0.0
    sim_elapsed_sec = 0.0
    t_start = time.perf_counter()
    source_revision = get_workspace_revision(ROOT)
    exec_model_enabled = bool(args.exec_model_enabled)
    requested_detail_rate_hz = max(0.01, float(args.detail_rate_hz))
    detail_rate_hz = max(1.0, requested_detail_rate_hz)
    if requested_detail_rate_hz < 1.0:
        sim_log(
            f'detail_rate_hz={requested_detail_rate_hz:.6g} was raised to 1.0 Hz; '
            'simulation detail CSV always records every lower-command cycle'
        )
    detail_interval_sec = 1.0 / detail_rate_hz
    exec_inner_dt_sec = min(max(0.05, float(args.exec_inner_dt_sec)), detail_interval_sec)
    exec_tau_sec = max(0.0, float(args.exec_tau_sec))
    exec_accel_limit_kmhps = float(args.exec_accel_limit_kmhps)
    exec_decel_limit_kmhps = float(args.exec_decel_limit_kmhps)
    exec_deadband_kmh = max(0.0, float(args.exec_deadband_kmh))
    exec_quantize_step_kmh = max(0.0, float(args.exec_quantize_step_kmh))
    exec_reaction_delay_sec = max(0.0, float(args.exec_reaction_delay_sec))
    exec_sim_time_sec = 0.0
    exec_polarization_v = 0.0
    exec_target_kmh = float(v_exec)
    exec_delay_queue = deque()
    exec_limiter = None
    if exec_model_enabled:
        exec_limiter = SmoothRateLimiter(
            min_value=0.0,
            max_value=v_max_kmh,
            tau_sec=exec_tau_sec,
            rise_rate=exec_accel_limit_kmhps if exec_accel_limit_kmhps > 0.0 else None,
            fall_rate=exec_decel_limit_kmhps if exec_decel_limit_kmhps > 0.0 else None,
            deadband=exec_deadband_kmh,
            quantize_step=exec_quantize_step_kmh,
            initial_value=v_exec,
        )
        exec_limiter.reset(v_exec, now=0.0)
        sim_log(
            'execution model enabled: '
            f'dt_inner={exec_inner_dt_sec:.2f}s tau={exec_tau_sec:.2f}s '
            f'accel={exec_accel_limit_kmhps:.2f} decel={exec_decel_limit_kmhps:.2f} '
            f'delay={exec_reaction_delay_sec:.2f}s'
        )
    def remaining_day_budget(sim_t_local, _k_idx):
        if schedule is None or not schedule.is_drive_time(sim_t_local):
            return None, None
        win = schedule.current_drive_window(sim_t_local)
        if win is None:
            return None, None
        _, t_end = win
        dt_sample = integration_step_seconds()
        t = sim_t_local
        E_pv = 0.0
        t_remain = 0.0
        while t < t_end and forecast_has_coverage(t):
            dt_local = min(dt_sample, max(0.0, (t_end - t).total_seconds()))
            if dt_local <= 0.0:
                break
            env = forecast_at_time(t, s_km, drive=True)
            P_pv = float(model.pv_power_mppt(env['G_poa'], env['Tcell_C']))
            E_pv += P_pv * (dt_local / 3600.0)
            t_remain += dt_local
            t += timedelta(seconds=dt_local)
        return E_pv, t_remain

    def budget_speed_limit(P_allow, d0):
        if P_allow is None:
            return None
        lo = 0.0
        hi = v_max_kmh
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            out = model.electrical_balance(
                mid / 3.6, d0['slope_pct'], z, Tb, d0['G_poa'], d0['Tcell_C'],
                headwind_ms=d0['headwind_ms'], ambient_temp_c=d0.get('Tamb_C'),
                elevation_m=d0.get('elevation_m', 0.0),
            )
            P_pack = float(out['P_pack'])
            if P_pack > P_allow:
                hi = mid
            else:
                lo = mid
        return float(lo)

    def forecast_at_time(t_utc, s_query_km=None, drive=True):
        if len(df) == 0:
            return dict(
                G_raw=0.0,
                G_drive_poa=0.0,
                G_stop_poa=0.0,
                G_control_stop_poa=0.0,
                G_poa=0.0,
                Tcell_drive_C=40.0,
                Tcell_stop_C=40.0,
                Tcell_control_stop_C=40.0,
                Tcell_C=40.0,
                Tamb_C=30.0,
                headwind_ms=0.0,
                elevation_m=0.0,
            )
        if forecast_grid is not None:
            ghi = interp_forecast_grid(forecast_grid, 'GHI', t_utc, s_query_km, 0.0)
            poa_drive_raw = interp_forecast_grid(forecast_grid, 'POA_drive', t_utc, s_query_km, ghi)
            poa_stop_ideal_raw = interp_forecast_grid(
                forecast_grid, 'POA_stop_ideal', t_utc, s_query_km, poa_drive_raw
            )
            poa_stop_raw = poa_drive_raw + args.stop_tilt_fraction * (poa_stop_ideal_raw - poa_drive_raw)
            poa_control_stop_raw = poa_drive_raw + args.control_stop_tilt_fraction * (
                poa_stop_ideal_raw - poa_drive_raw
            )
            tamb = interp_forecast_grid(forecast_grid, 'Tamb_C', t_utc, s_query_km, 30.0)
            tcell_drive = interp_forecast_grid(
                forecast_grid,
                'Tcell_drive_C',
                t_utc,
                s_query_km,
                interp_forecast_grid(forecast_grid, 'Tcell_C', t_utc, s_query_km, tamb),
            )
            tcell_stop_ideal = interp_forecast_grid(
                forecast_grid, 'Tcell_stop_ideal_C', t_utc, s_query_km, tcell_drive
            )
            tcell_stop = tcell_drive + args.stop_tilt_fraction * (tcell_stop_ideal - tcell_drive)
            tcell_control_stop = tcell_drive + args.control_stop_tilt_fraction * (
                tcell_stop_ideal - tcell_drive
            )
            headwind = interp_forecast_grid(forecast_grid, 'headwind_ms', t_utc, s_query_km, 0.0)
            G_raw = float(ghi) * args.solar_gain
            G_drive_poa = float(poa_drive_raw) * args.solar_gain * args.poa_gain_drive
            G_stop_poa = float(poa_stop_raw) * args.solar_gain * args.poa_gain_stop
            G_control_stop_poa = (
                float(poa_control_stop_raw) * args.solar_gain * args.poa_gain_stop
            )
            return dict(
                G_raw=G_raw,
                G_drive_poa=G_drive_poa,
                G_stop_poa=G_stop_poa,
                G_control_stop_poa=G_control_stop_poa,
                G_poa=G_drive_poa if drive else G_stop_poa,
                Tcell_drive_C=float(tcell_drive),
                Tcell_stop_C=float(tcell_stop),
                Tcell_control_stop_C=float(tcell_control_stop),
                Tcell_C=float(tcell_drive if drive else tcell_stop),
                Tamb_C=float(tamb),
                headwind_ms=float(headwind),
                elevation_m=get_profile_val(route_profile, float(s_query_km or 0.0), 'elev_m', 0.0),
            )
        if forecast_time_ns is not None:
            idx = int(np.searchsorted(forecast_time_ns, timestamp_ns(t_utc)) - 1)
            idx = int(np.clip(idx, 0, len(df) - 1))
        else:
            elapsed = (t_utc - start_utc).total_seconds()
            idx = int(np.clip(elapsed / max(args.dt, 1e-3), 0, len(df) - 1))
        row = df.iloc[idx]
        G_raw = float(row.get('GHI', 0.0)) * args.solar_gain
        poa_drive_raw = float(row.get('POA_drive', row.get('GHI', 0.0)))
        poa_stop_ideal_raw = float(row.get('POA_stop_ideal', poa_drive_raw))
        poa_stop_raw = poa_drive_raw + args.stop_tilt_fraction * (poa_stop_ideal_raw - poa_drive_raw)
        poa_control_stop_raw = poa_drive_raw + args.control_stop_tilt_fraction * (
            poa_stop_ideal_raw - poa_drive_raw
        )
        G_drive_poa = poa_drive_raw * args.solar_gain * args.poa_gain_drive
        G_stop_poa = poa_stop_raw * args.solar_gain * args.poa_gain_stop
        G_control_stop_poa = poa_control_stop_raw * args.solar_gain * args.poa_gain_stop
        tcell_drive = float(row.get('Tcell_drive_C', row.get('Tcell_C', 40.0)))
        tcell_stop_ideal = float(row.get('Tcell_stop_ideal_C', tcell_drive))
        tcell_stop = tcell_drive + args.stop_tilt_fraction * (tcell_stop_ideal - tcell_drive)
        tcell_control_stop = tcell_drive + args.control_stop_tilt_fraction * (
            tcell_stop_ideal - tcell_drive
        )
        return dict(
            G_raw=G_raw,
            G_drive_poa=G_drive_poa,
            G_stop_poa=G_stop_poa,
            G_control_stop_poa=G_control_stop_poa,
            G_poa=G_drive_poa if drive else G_stop_poa,
            Tcell_drive_C=tcell_drive,
            Tcell_stop_C=tcell_stop,
            Tcell_control_stop_C=tcell_control_stop,
            Tcell_C=tcell_drive if drive else tcell_stop,
            Tamb_C=float(row.get('Tamb_C', 30.0)),
            headwind_ms=float(row.get('headwind_ms', 0.0)),
            elevation_m=get_profile_val(route_profile, float(s_query_km or 0.0), 'elev_m', 0.0),
        )

    def apply_stop_poa(env, *, control_stop=False):
        irradiance_key = 'G_control_stop_poa' if control_stop else 'G_stop_poa'
        temperature_key = 'Tcell_control_stop_C' if control_stop else 'Tcell_stop_C'
        env['G_poa'] = float(env.get(irradiance_key, env.get('G_raw', env.get('G_poa', 0.0))))
        env['Tcell_C'] = float(env.get(temperature_key, env.get('Tcell_C', env.get('Tamb_C', 30.0))))
        env['panel_stop_mode'] = 'control_horizontal' if control_stop else 'camp_or_strategy_tilt'
        return env

    def reference_speed_command(t_utc: datetime, s_now_km: float) -> float | None:
        if not ref_speed_tracking_enabled:
            return None
        ref_s_now = reference_distance_at_time(t_utc)
        if ref_s_now is None:
            return None
        base_speed_kmh = reference_value_at_time(t_utc, 'speed_kmh')
        if base_speed_kmh is None:
            t_future = t_utc + timedelta(seconds=max(ref_speed_tracking_lookahead_sec, 1.0))
            ref_s_future = reference_distance_at_time(t_future)
            if ref_s_future is not None:
                base_speed_kmh = max(0.0, (ref_s_future - ref_s_now) * 3600.0 / max(ref_speed_tracking_lookahead_sec, 1.0))
            else:
                base_speed_kmh = 0.0
        lag_km = max(0.0, float(ref_s_now) - float(s_now_km))
        lead_km = max(0.0, float(s_now_km) - float(ref_s_now))
        correction_kmh = ref_speed_tracking_lag_gain * lag_km - ref_speed_tracking_lead_gain * lead_km
        correction_kmh = float(np.clip(correction_kmh, -ref_speed_tracking_max_correction, ref_speed_tracking_max_correction))
        return max(0.0, float(base_speed_kmh) * ref_speed_tracking_gain + correction_kmh)

    def resolved_headwind_ms(env: dict, s_query_km: float) -> float:
        weather_value = env.get('headwind_ms')
        try:
            weather_value = float(weather_value)
        except (TypeError, ValueError):
            weather_value = float('nan')
        if np.isfinite(weather_value):
            return weather_value
        return get_profile_val(route_profile, s_query_km, 'headwind_ms', 0.0)

    def integrate_stationary_duration(t_utc, z, Tb, s_km, dt_wait, *, control_stop=False):
        dt_wait = max(0.0, float(dt_wait))
        if dt_wait <= 0.0:
            return t_utc, z, Tb, 0.0
        slope_pct = get_profile_val(route_profile, s_km, 'slope_pct', 0.0)
        dt_sample = choose_stationary_integration_step_seconds(
            args.dt,
            forecast_native_dt_sec,
            stationary_prediction_step_sec,
        )
        remaining = dt_wait
        t_cursor = t_utc
        z_cur = float(z)
        Tb_cur = float(Tb)
        while remaining > 1.0e-9 and forecast_has_coverage(t_cursor):
            dt_local = min(dt_sample, remaining)
            env = forecast_at_time(t_cursor, s_km, drive=False)
            if control_stop:
                apply_stop_poa(env, control_stop=True)
            headwind_ms = resolved_headwind_ms(env, s_km)
            out = model.electrical_balance(
                0.0,
                slope_pct,
                z_cur,
                Tb_cur,
                env['G_poa'],
                env['Tcell_C'],
                headwind_ms=headwind_ms,
                aux_power_w=model.scheduled_auxiliary_power(
                    is_driving=False,
                    irradiance_wm2=env['G_poa'],
                ),
                ambient_temp_c=env.get('Tamb_C'),
                elevation_m=env.get('elevation_m', 0.0),
            )
            P_pack = float(out['P_pack'])
            loss_int = float(out['losses_int'])
            z_cur = model.soc_step(
                z_cur,
                P_pack,
                dt_local,
                current_a=float(out['I']),
                Tbat_C=Tb_cur,
            )
            Tb_cur = Tb_cur + (dt_local / 1800.0) * (env['Tamb_C'] - Tb_cur) + (loss_int * dt_local) / 50000.0
            z_cur = float(np.clip(z_cur, p.soc_min, p.soc_max))
            Tb_cur = float(np.clip(Tb_cur, p.T_min, p.T_max))
            t_cursor += timedelta(seconds=dt_local)
            remaining -= dt_local
        return t_cursor, float(z_cur), float(Tb_cur), float(dt_wait - remaining)

    def step_wait(t_utc, z, Tb, s_km):
        if schedule is None or schedule.is_drive_time(t_utc):
            return t_utc, z, Tb, 0.0
        t_start = schedule.next_drive_start(t_utc)
        dt_wait = max(0.0, (t_start - t_utc).total_seconds())
        return integrate_stationary_duration(t_utc, z, Tb, s_km, dt_wait)

    def mpc_solve_distance(
        t0_utc,
        s0_km,
        z0,
        Tb0,
        v0_kmh,
        v_init=None,
        v_init_s_km=None,
    ):
        horizon = build_upper_distance_horizon(
            mode=upper_horizon_mode,
            s0_km=s0_km,
            race_km=race_km,
            ds_km=upper_ds_km,
            horizon_km=upper_horizon_km,
            max_steps=upper_max_steps,
            ctrl_km=upper_ctrl_km,
            adaptive_min_ds_km=upper_adaptive_min_ds_km,
            adaptive_max_ds_km=upper_adaptive_max_ds_km,
            adaptive_growth=upper_adaptive_growth,
        )
        ds_seq = np.array(horizon.ds_seq_km, dtype=float)
        seg_s = np.array(horizon.seg_s_km, dtype=float)
        Np = int(len(ds_seq))
        if Np <= 0:
            return (
                v0_kmh,
                [{'v_kmh': v0_kmh, 'dt_sec': args.dt}],
                np.array([v0_kmh], dtype=float),
                np.array([float(s0_km)], dtype=float),
            )

        v_min_solver = max(0.1, float(upper_vmin_kmh))
        ctrl_s = np.array(horizon.ctrl_s_km, dtype=float)
        ctrl_s_abs = absolute_control_distances(s0_km, ctrl_s)
        Nc = int(len(ctrl_s))

        if (
            v_init is not None
            and v_init_s_km is not None
            and len(v_init) == len(v_init_s_km)
        ):
            x0 = shift_upper_policy_warm_start(
                v_init_s_km,
                v_init,
                ctrl_s_abs,
                minimum_speed_kmh=v_min_solver,
                maximum_speed_kmh=v_max_kmh,
            )
        elif v_init is not None and len(v_init) == Nc:
            x0 = np.array(v_init, dtype=float)
        elif initial_upper_policy_df is not None and not initial_upper_policy_df.empty:
            x0 = np.interp(
                ctrl_s_abs,
                initial_upper_policy_df['s_km'].to_numpy(dtype=float),
                initial_upper_policy_df['v_kmh'].to_numpy(dtype=float),
            )
            x0 = np.clip(x0, v_min_solver, v_max_kmh)
        else:
            x0 = np.array([v_max_kmh] * Nc, dtype=float)
        bounds = [(v_min_solver, v_max_kmh)] * Nc

        idx = np.searchsorted(ctrl_s, seg_s, side='right') - 1
        idx = np.clip(idx, 0, Nc - 1)
        idx_next = np.clip(idx + 1, 0, Nc - 1)
        denom = np.maximum(ctrl_s[idx_next] - ctrl_s[idx], 1.0e-6)
        alpha = (seg_s - ctrl_s[idx]) / denom

        def expand_ctrl(u_vec):
            return (1.0 - alpha) * u_vec[idx] + alpha * u_vec[idx_next]

        def build_balance_seed():
            u_seed = np.array(x0, dtype=float)
            z_seed = float(z0)
            Tb_seed = float(Tb0)
            s_seed = float(s0_km)
            t_seed = t0_utc
            v_prev_seed = float(v0_kmh)
            for idx_ctrl in range(Nc):
                t_seed, z_seed, Tb_seed, _ = step_wait(t_seed, z_seed, Tb_seed, s_seed)
                vmax_local = get_profile_val(speed_profile, s_seed, 'v_max_kmh', v_max_kmh)
                vmin_local = v_min_solver
                if schedule is not None:
                    limits = schedule.speed_limits(t_seed)
                    if limits is not None:
                        vmin_local = max(vmin_local, float(limits[0]))
                        vmax_local = min(vmax_local, float(limits[1]))
                if vmax_local < vmin_local:
                    u_seed[idx_ctrl] = max(0.0, vmax_local)
                    continue
                candidate_grid = np.linspace(vmin_local, vmax_local, num=max(5, min(13, int((vmax_local - vmin_local) / 4.0) + 2)))
                env = forecast_at_time(t_seed, s_seed, drive=True)
                slope_pct = get_profile_val(route_profile, s_seed, 'slope_pct', 0.0)
                headwind_ms = resolved_headwind_ms(env, s_seed)
                best_v = float(np.clip(v_prev_seed, vmin_local, vmax_local))
                best_score = float("inf")
                for v_test in candidate_grid:
                    out = model.electrical_balance(
                        v_test / 3.6, slope_pct, z_seed, Tb_seed, env['G_poa'], env['Tcell_C'],
                        headwind_ms=headwind_ms, ambient_temp_c=env.get('Tamb_C'),
                        elevation_m=env.get('elevation_m', 0.0),
                    )
                    p_pack = float(out['P_pack'])
                    score = abs(p_pack) + 0.35 * ((float(v_test) - float(v_prev_seed)) ** 2)
                    if score < best_score:
                        best_score = score
                        best_v = float(v_test)
                u_seed[idx_ctrl] = best_v
                if idx_ctrl + 1 < len(ctrl_s):
                    ds_ctrl = max(0.0, float(ctrl_s[idx_ctrl + 1] - ctrl_s[idx_ctrl]))
                else:
                    ds_ctrl = max(float(ds_seq[-1]), float(upper_ds_km))
                target_s_km = s_seed + ds_ctrl
                crossed_stops = [
                    stop
                    for stop in stop_queue
                    if s_seed + 1.0e-9 < float(stop.get('s_km', 0.0)) <= target_s_km + 1.0e-9
                ]
                stop_by_distance = {
                    float(stop.get('s_km', 0.0)): stop for stop in crossed_stops
                }
                seed_edges = sorted(set([*stop_by_distance, float(target_s_km)]))
                stopped_in_chunk = False
                for edge_s_km in seed_edges:
                    ds_leg_km = max(0.0, float(edge_s_km) - s_seed)
                    if ds_leg_km > 1.0e-9:
                        dt_seed = ds_leg_km / max(best_v, 1.0e-3) * 3600.0
                        env_leg = forecast_at_time(t_seed, s_seed, drive=True)
                        slope_leg = average_profile(
                            route_profile, s_seed, edge_s_km, 'slope_pct', 0.0
                        )
                        headwind_leg = resolved_headwind_ms(env_leg, s_seed)
                        out = model.electrical_balance(
                            best_v / 3.6,
                            slope_leg,
                            z_seed,
                            Tb_seed,
                            env_leg['G_poa'],
                            env_leg['Tcell_C'],
                            headwind_ms=headwind_leg,
                            ambient_temp_c=env_leg.get('Tamb_C'),
                            elevation_m=env_leg.get('elevation_m', 0.0),
                        )
                        z_seed = float(np.clip(model.soc_step(
                            z_seed,
                            float(out['P_pack']),
                            dt_seed,
                            current_a=float(out['I']),
                            Tbat_C=Tb_seed,
                        ), p.soc_min, p.soc_max))
                        Tb_seed = float(np.clip(
                            Tb_seed + (dt_seed / 1800.0) * (env_leg['Tamb_C'] - Tb_seed)
                            + (float(out['losses_int']) * dt_seed) / 50000.0,
                            p.T_min,
                            p.T_max,
                        ))
                        t_seed += timedelta(seconds=dt_seed)
                        s_seed = float(edge_s_km)
                    stop = stop_by_distance.get(float(edge_s_km))
                    if stop is not None:
                        dwell_sec = max(0.0, float(stop.get('dwell_sec', stop.get('dwell_s', 0.0))))
                        t_seed, z_seed, Tb_seed, dwell_done = integrate_stationary_duration(
                            t_seed,
                            z_seed,
                            Tb_seed,
                            s_seed,
                            dwell_sec,
                            control_stop=True,
                        )
                        stopped_in_chunk = stopped_in_chunk or dwell_done > 1.0e-9
                v_prev_seed = 0.0 if stopped_in_chunk else best_v
            return np.array(u_seed, dtype=float)

        selected_prediction = {}

        def cost(u_vec, capture_trace=False):
            z = float(z0)
            Tb = float(Tb0)
            s_km = float(s0_km)
            t_utc = t0_utc
            v_prev = float(v0_kmh)
            p_pack_prev = None
            elapsed_plan_sec = 0.0
            J = 0.0
            soc_violation_sq = 0.0
            min_predicted_soc = float(z)
            prediction_trace = []
            v_seq = expand_ctrl(u_vec)
            horizon_target_s_km = float(s0_km + np.sum(ds_seq))
            predicted_stop_idx = 0
            while (
                predicted_stop_idx < len(stop_queue)
                and float(stop_queue[predicted_stop_idx].get('s_km', 0.0)) <= s_km + 1.0e-9
            ):
                predicted_stop_idx += 1

            def finish_cost(value, status):
                status_text = str(status)
                missing_distance_km = max(0.0, horizon_target_s_km - s_km)
                mission_violation_sq = float(soc_violation_sq)
                if status_text != 'horizon_complete':
                    missing_fraction = missing_distance_km / max(1.0, horizon_target_s_km - s0_km)
                    # A truncated prediction is always lexicographically worse than
                    # every full-horizon feasible candidate, irrespective of soft weights.
                    mission_violation_sq += 1.0 + missing_fraction * missing_fraction
                mission_feasible = bool(
                    status_text == 'horizon_complete' and mission_violation_sq <= 1.0e-12
                )
                final_value = float(value)
                if upper_cost_cfg.objective_mode in {'fastest', 'fastest_feasible', 'minimum_time'}:
                    final_value = (
                        float(elapsed_plan_sec)
                        if mission_feasible
                        else 1.0e18 + 1.0e15 * mission_violation_sq + float(elapsed_plan_sec)
                    )
                if capture_trace:
                    selected_prediction.clear()
                    selected_prediction.update(
                        {
                        'status': status_text,
                        'objective': final_value,
                        'terminal_time_utc': t_utc.isoformat(),
                        'terminal_distance_km': float(s_km),
                        'target_distance_km': float(horizon_target_s_km),
                        'missing_distance_km': float(missing_distance_km),
                        'terminal_soc': float(z),
                        'minimum_soc': float(min_predicted_soc),
                        'soc_violation_sq': float(soc_violation_sq),
                        'mission_violation_sq': float(mission_violation_sq),
                        'mission_feasible': mission_feasible,
                        'terminal_tb_c': float(Tb),
                        'elapsed_plan_sec': float(elapsed_plan_sec),
                        }
                    )
                    selected_prediction['trace'] = prediction_trace
                return final_value
            for k_i in range(Np):
                remaining_segment_km = float(ds_seq[k_i])
                while remaining_segment_km > 1.0e-9:
                    wait_start_time = t_utc
                    wait_start_soc = float(z)
                    wait_start_tb = float(Tb)
                    dt_wait = 0.0
                    if predicted_stop_idx < len(stop_queue):
                        stop_item = stop_queue[predicted_stop_idx]
                        stop_s_km = float(stop_item.get('s_km', 0.0))
                        if s_km >= stop_s_km - 1.0e-7:
                            dwell_sec = max(0.0, float(stop_item.get('dwell_sec', 1800.0)))
                            t_utc, z, Tb, dwell_done = integrate_stationary_duration(
                                t_utc,
                                z,
                                Tb,
                                s_km,
                                dwell_sec,
                                control_stop=True,
                            )
                            dt_wait += dwell_done
                            predicted_stop_idx += 1
                    t_utc, z, Tb, schedule_wait = step_wait(t_utc, z, Tb, s_km)
                    dt_wait += schedule_wait
                    elapsed_plan_sec += dt_wait
                    if dt_wait > 1.0e-9:
                        v_prev = 0.0
                    if capture_trace and dt_wait > 1.0e-9:
                        prediction_trace.append(
                            {
                                'phase': 'stationary',
                                'segment_index': int(k_i),
                                'time_utc': wait_start_time.isoformat(),
                                'time_end_utc': t_utc.isoformat(),
                                'dt_sec': float(dt_wait),
                                's_km': float(s_km),
                                's_end_km': float(s_km),
                                'v_kmh': 0.0,
                                'soc': wait_start_soc,
                                'soc_end': float(z),
                                'Tb_C': wait_start_tb,
                                'Tb_end_C': float(Tb),
                            }
                        )
                    if not forecast_has_coverage(t_utc):
                        missing_km = max(0.0, horizon_target_s_km - s_km)
                        return finish_cost(
                            J + upper_cost_cfg.constraint_penalty * (1.0 + missing_km) ** 2,
                            'forecast_exhausted',
                        )

                    v_k = float(v_seq[k_i])
                    vmax_local = get_profile_val(speed_profile, s_km, 'v_max_kmh', v_max_kmh)
                    if vmax_local >= v_min_solver:
                        v_k = max(v_min_solver, min(v_k, vmax_local))
                    else:
                        v_k = max(0.0, min(v_k, vmax_local))
                    limits = schedule.speed_limits(t_utc) if schedule is not None else None
                    if limits is not None:
                        v_k = max(float(limits[0]), min(v_k, float(limits[1])))
                    if v_k <= 1.0e-6:
                        missing_km = max(0.0, horizon_target_s_km - s_km)
                        return finish_cost(
                            J + upper_cost_cfg.constraint_penalty * (1.0 + missing_km) ** 2,
                            'zero_speed_before_horizon_end',
                        )

                    max_chunk_sec = integration_step_seconds()
                    if schedule is not None:
                        win = schedule.current_drive_window(t_utc)
                        if win is None:
                            missing_km = max(0.0, horizon_target_s_km - s_km)
                            return finish_cost(
                                J + upper_cost_cfg.constraint_penalty * (1.0 + missing_km) ** 2,
                                'outside_drive_window',
                            )
                        max_chunk_sec = min(max_chunk_sec, max(0.0, (win[1] - t_utc).total_seconds()))
                    if max_chunk_sec <= 1.0e-9:
                        t_utc += timedelta(microseconds=1)
                        continue

                    ds_chunk_km = min(remaining_segment_km, v_k * max_chunk_sec / 3600.0)
                    if predicted_stop_idx < len(stop_queue):
                        stop_s_km = float(stop_queue[predicted_stop_idx].get('s_km', 0.0))
                        if s_km < stop_s_km < s_km + ds_chunk_km:
                            ds_chunk_km = stop_s_km - s_km
                    dt_travel = ds_chunk_km / v_k * 3600.0
                    env = forecast_at_time(t_utc, s_km, drive=True)
                    slope_pct = average_profile(
                        route_profile, s_km, s_km + ds_chunk_km, 'slope_pct', 0.0
                    )
                    headwind_ms = resolved_headwind_ms(env, s_km)
                    kinetic_delta_wh = 0.5 * p.m * (
                        (v_k / 3.6) ** 2 - (v_prev / 3.6) ** 2
                    ) / 3600.0
                    inertial_power_w = kinetic_delta_wh * 3600.0 / max(dt_travel, 1.0e-9)
                    out = model.electrical_balance(
                        v_k / 3.6,
                        slope_pct,
                        z,
                        Tb,
                        env['G_poa'],
                        env['Tcell_C'],
                        headwind_ms=headwind_ms,
                        inertial_power_w=inertial_power_w,
                        ambient_temp_c=env.get('Tamb_C'),
                        elevation_m=env.get('elevation_m', 0.0),
                    )
                    I = float(out['I'])
                    V = float(out['V'])
                    P_pv = float(out.get('P_pv', 0.0))
                    P_pack = float(out['P_pack'])
                    loss_int = float(out['losses_int'])
                    loss_line = float(out.get('losses_line', 0.0))
                    P_mech_wheel = float(out.get('P_mech_wheel', 0.0))
                    kinetic_step_wh = max(0.0, kinetic_delta_wh)
                    z_next_raw = model.soc_step(
                        z,
                        P_pack,
                        dt_travel,
                        current_a=I,
                        Tbat_C=Tb,
                    )
                    min_predicted_soc = min(min_predicted_soc, float(z_next_raw))
                    soc_violation_sq += max(0.0, float(term_soc_min) - float(z_next_raw)) ** 2
                    # At the upper bound the MPPT/battery controller curtails PV;
                    # excess available solar is not a mission infeasibility.
                    z_next = float(np.clip(z_next_raw, p.soc_min, p.soc_max))
                    Tb_next = Tb + (dt_travel / 1800.0) * (env['Tamb_C'] - Tb) + (loss_int * dt_travel) / 50000.0
                    forces = model.resistive_forces(
                        v_k / 3.6, slope_pct, headwind_ms=headwind_ms,
                        ambient_temp_c=env.get('Tamb_C'), elevation_m=env.get('elevation_m', 0.0),
                    )
                    if schedule is not None and soc_day_end_target > 0.0:
                        win = schedule.current_drive_window(t_utc)
                        if win is not None:
                            t_start, t_end = win
                            if t_end > t_start:
                                prog = (t_utc - t_start).total_seconds() / (t_end - t_start).total_seconds()
                                prog = max(0.0, min(1.0, prog))
                                soc_line = z0 + (soc_day_end_target - z0) * prog
                            else:
                                soc_line = None
                        else:
                            soc_line = None
                    else:
                        soc_line = None

                    t_next = t_utc + timedelta(seconds=dt_travel)
                    s_next_km = s_km + ds_chunk_km
                    ref_s_next = reference_distance_at_time(t_next)
                    progress_lag_km = max(0.0, float(ref_s_next) - s_next_km) if ref_s_next is not None else 0.0
                    day_end_crossing = bool(
                        schedule is not None and schedule.is_drive_time(t_utc) and not schedule.is_drive_time(t_next)
                    )
                    elapsed_plan_sec += dt_travel
                    J += upper_stage_cost(
                        upper_cost_cfg,
                        dt_wait=dt_wait,
                        dt_travel=dt_travel,
                        v_kmh=v_k,
                        v_prev_kmh=v_prev,
                        vmax_local_kmh=vmax_local,
                        drive_limits=limits,
                        dv_limit_kmhps=dv_max_kmhps,
                        I_a=I,
                        V_v=V,
                        P_pv_w=P_pv,
                        P_pack_w=P_pack,
                        P_pack_prev_w=p_pack_prev,
                        P_mech_wheel_w=P_mech_wheel,
                        losses_int_w=loss_int,
                        losses_line_w=loss_line,
                        F_aero_n=float(forces.get('F_aero', 0.0)),
                        kinetic_step_wh=kinetic_step_wh,
                        z_next=z_next,
                        Tb_next_c=Tb_next,
                        term_soc_min=term_soc_min,
                        soc_min=p.soc_min,
                        soc_max=p.soc_max,
                        temp_min_c=p.T_min,
                        temp_max_c=p.T_max,
                        day_end_soc_min=upper_day_end_soc_min,
                        day_end_crossing=day_end_crossing,
                        soc_day_end_max=soc_day_end_max,
                        soc_day_track_target=soc_line,
                        soc_day_track_tol=soc_day_end_tol,
                        I_max=p.I_max,
                        I_chg_min=p.I_chg_min,
                        V_min=p.V_min,
                        V_max=p.V_max,
                        time_ahead_h=elapsed_plan_sec / 3600.0,
                        progress_lag_km=progress_lag_km,
                    )

                    if capture_trace:
                        prediction_trace.append(
                            {
                                'phase': 'drive',
                                'segment_index': int(k_i),
                                'time_utc': t_utc.isoformat(),
                                'time_end_utc': t_next.isoformat(),
                                'dt_sec': float(dt_travel),
                                's_km': float(s_km),
                                's_end_km': float(s_next_km),
                                'v_kmh': float(v_k),
                                'soc': float(z),
                                'soc_end': float(z_next),
                                'Tb_C': float(Tb),
                                'Tb_end_C': float(Tb_next),
                                'G_poa': float(env['G_poa']),
                                'Tcell_C': float(env['Tcell_C']),
                                'slope_pct': float(slope_pct),
                                'headwind_ms': float(headwind_ms),
                                'P_pv': float(P_pv),
                                'P_road_load': float(out.get('P_road_load', 0.0)),
                                'P_inertia': float(out.get('P_inertia', 0.0)),
                                'P_pack': float(P_pack),
                                'I': float(I),
                                'V': float(V),
                            }
                        )

                    t_utc = t_next
                    s_km = s_next_km
                    z, Tb = z_next, Tb_next
                    v_prev = v_k
                    p_pack_prev = P_pack
                    remaining_segment_km -= ds_chunk_km
            ref_s_terminal = reference_distance_at_time(t_utc)
            progress_terminal_lag_km = max(0.0, float(ref_s_terminal) - s_km) if ref_s_terminal is not None else 0.0
            J += upper_terminal_cost(
                upper_cost_cfg,
                z_terminal=z,
                term_soc_min=term_soc_min,
                soc_finish_target=soc_finish_target,
                soc_finish_tol=soc_finish_tol,
                progress_terminal_lag_km=progress_terminal_lag_km,
            )
            if soc_finish_target > 0.0:
                soc_violation_sq += max(
                    0.0,
                    float(z) - (float(soc_finish_target) + max(0.0, float(soc_finish_tol))),
                ) ** 2
            return finish_cost(J, 'horizon_complete')

        sim_log(f"upper solve start: s_km={s0_km:.1f} Np={Np} Nc={Nc} maxiter={upper_max_iter}")
        checkpoint_base = Path(args.latest_manifest_json) if args.latest_manifest_json else Path(args.out_csv)
        progress_path = checkpoint_base.with_name('upper_solver_progress.json')

        def save_solver_progress(progress: dict) -> None:
            payload = {
                'generated_utc': datetime.now(timezone.utc).isoformat(),
                'profile_yaml': args.profile_yaml,
                's_km': float(s0_km),
                'prediction_steps': int(Np),
                'control_dimensions': int(Nc),
                **dict(progress),
            }
            ensure_parent_dir(str(progress_path))
            tmp_path = progress_path.with_suffix(progress_path.suffix + '.tmp')
            with tmp_path.open('w', encoding='utf-8') as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            tmp_path.replace(progress_path)
            sim_log(
                f"upper solve progress: stage={payload.get('stage', '')} "
                f"completed={payload.get('completed', '')}/{payload.get('total', '')} "
                f"best={payload.get('best_fun', '')}"
            )

        if upper_lock_initial_policy:
            if initial_upper_policy_df is None or initial_upper_policy_df.empty:
                raise ValueError('mpc.upper_lock_initial_policy requires paths.initial_upper_policy_csv')
            u_seq = np.asarray(x0, dtype=float)
            solve_info = {
                'success': True,
                'method': 'locked_external_policy',
                'label': 'mesh_validation_policy',
                'message': 'optimization intentionally bypassed for fixed-policy mesh validation',
                # The common trace pass below evaluates this fixed policy once.
                # Re-evaluating here doubles the 100 m full-course replay cost.
                'fun': float('nan'),
                'nit': 0,
                'cem_used': False,
                'shgo_used': False,
                'shgo_nfev': 0,
                'shgo_local_minima': 0,
                'discrete_global_proof': False,
                'discrete_grid_levels': 0,
                'discrete_grid_values': [],
                'discrete_grid_candidates': 0,
                'discrete_grid_nonfinite': 0,
                'discrete_grid_best_fun': float('inf'),
                'discrete_grid_best_x': [],
                'deterministic_seed_candidates': 1,
                'deterministic_seed_nonfinite': 0,
                'finite_library_candidates': 1,
                'selected_x': u_seq.tolist(),
                'selected_no_worse_than_grid': False,
                'finite_library_global_proof': False,
                'continuous_global_proof': False,
                'certificate_scope': 'fixed-policy mesh validation only',
                'candidates_evaluated': 1,
            }
        else:
            u_seq, solve_info = hybrid_bounded_minimize(
                cost,
                x0,
                bounds,
                maxiter=int(upper_max_iter),
                structured_seeds=[("balance_seed", build_balance_seed())],
                cem_enabled=bool(upper_global_search_enabled),
                cem_mode=upper_global_search_mode,
                cem_generations=int(upper_cem_generations),
                cem_population=int(upper_cem_population),
                cem_elite=int(upper_cem_elite),
                local_refine_topk=int(upper_local_refine_topk),
                rng_seed=int(max(0.0, round(s0_km * 10.0))),
                shgo_samples=int(upper_shgo_samples),
                shgo_iters=int(upper_shgo_iters),
                cert_grid_levels=int(upper_cert_grid_levels),
                cert_grid_values=[float(value) for value in upper_cert_grid_values],
                cert_max_evaluations=int(upper_cert_max_evaluations),
                cert_workers=int(upper_cert_workers),
                progress_callback=save_solver_progress,
                cert_progress_interval=int(cfg.get('mpc', {}).get('upper_cert_progress_interval', 25)),
            )
        selected_cost_recheck = cost(np.asarray(u_seq, dtype=float), capture_trace=True)
        if upper_lock_initial_policy:
            solve_info['fun'] = float(selected_cost_recheck)
        prediction_trace_rows = list(selected_prediction.pop('trace', []))
        prediction_trace_path = checkpoint_base.with_name(
            f"upper_selected_prediction_trace_{int(round(float(s0_km) * 1000.0)):010d}.csv"
        )
        if prediction_trace_rows:
            ensure_parent_dir(str(prediction_trace_path))
            pd.DataFrame(prediction_trace_rows).to_csv(prediction_trace_path, index=False)
            solve_info['selected_prediction_trace_csv'] = str(prediction_trace_path)
        else:
            solve_info['selected_prediction_trace_csv'] = ''
        solve_info['selected_cost_recheck'] = float(selected_cost_recheck)
        solve_info['selected_prediction'] = dict(selected_prediction)
        solve_info['selected_mission_feasible'] = bool(selected_prediction.get('mission_feasible', False))
        sim_log(
            "upper solve done: "
            f"success={bool(solve_info.get('success', False))} "
            f"method={solve_info.get('method', '')} "
            f"label={solve_info.get('label', '')} "
            f"cem_used={bool(solve_info.get('cem_used', False))} "
            f"candidates={int(solve_info.get('candidates_evaluated', 0))} "
            f"fun={float(solve_info.get('fun', float('nan'))):.2f}"
        )
        checkpoint_path = checkpoint_base.with_name('upper_solver_checkpoint.json')
        ensure_parent_dir(str(checkpoint_path))
        checkpoint_payload = {
            'generated_utc': datetime.now(timezone.utc).isoformat(),
            'profile_yaml': args.profile_yaml,
            's_km': float(s0_km),
            'prediction_steps': int(Np),
            'control_dimensions': int(Nc),
            'u_seq_kmh': np.asarray(u_seq, dtype=float).tolist(),
            'solve_info': {
                key: solve_info.get(key)
                for key in (
                    'success', 'method', 'label', 'message', 'fun', 'nit',
                    'cem_used', 'shgo_used', 'shgo_nfev', 'shgo_local_minima',
                    'discrete_global_proof', 'discrete_grid_levels',
                    'discrete_grid_values',
                    'discrete_grid_candidates', 'discrete_grid_nonfinite',
                    'discrete_grid_best_fun', 'discrete_grid_best_x',
                    'deterministic_seed_candidates', 'finite_library_candidates',
                    'deterministic_seed_nonfinite', 'selected_no_worse_than_grid',
                    'selected_x',
                    'finite_library_global_proof',
                    'selected_cost_recheck', 'selected_prediction',
                    'selected_prediction_trace_csv', 'selected_mission_feasible',
                    'continuous_global_proof', 'certificate_scope',
                    'candidates_evaluated',
                )
            },
        }
        with checkpoint_path.open('w', encoding='utf-8') as handle:
            json.dump(checkpoint_payload, handle, ensure_ascii=False, indent=2, default=str)
        sim_log(f"upper checkpoint saved: {checkpoint_path}")
        upper_solve_log.append(
            {
                's_km': float(s0_km),
                'prediction_steps': int(Np),
                'control_dimensions': int(Nc),
                'success': bool(solve_info.get('success', False)),
                'method': str(solve_info.get('method', '')),
                'label': str(solve_info.get('label', '')),
                'message': str(solve_info.get('message', '')),
                'cem_used': bool(solve_info.get('cem_used', False)),
                'shgo_used': bool(solve_info.get('shgo_used', False)),
                'shgo_nfev': int(solve_info.get('shgo_nfev', 0)),
                'shgo_local_minima': int(solve_info.get('shgo_local_minima', 0)),
                'discrete_global_proof': bool(solve_info.get('discrete_global_proof', False)),
                'discrete_grid_levels': int(solve_info.get('discrete_grid_levels', 0)),
                'discrete_grid_values': list(solve_info.get('discrete_grid_values', [])),
                'discrete_grid_candidates': int(solve_info.get('discrete_grid_candidates', 0)),
                'discrete_grid_nonfinite': int(solve_info.get('discrete_grid_nonfinite', 0)),
                'discrete_grid_best_fun': float(solve_info.get('discrete_grid_best_fun', float('nan'))),
                'discrete_grid_best_x': list(solve_info.get('discrete_grid_best_x', [])),
                'deterministic_seed_candidates': int(solve_info.get('deterministic_seed_candidates', 0)),
                'deterministic_seed_nonfinite': int(solve_info.get('deterministic_seed_nonfinite', 0)),
                'finite_library_candidates': int(solve_info.get('finite_library_candidates', 0)),
                'selected_x': list(solve_info.get('selected_x', [])),
                'selected_no_worse_than_grid': bool(solve_info.get('selected_no_worse_than_grid', False)),
                'finite_library_global_proof': bool(solve_info.get('finite_library_global_proof', False)),
                'selected_cost_recheck': float(solve_info.get('selected_cost_recheck', float('nan'))),
                'selected_prediction': dict(solve_info.get('selected_prediction', {})),
                'selected_prediction_trace_csv': str(solve_info.get('selected_prediction_trace_csv', '')),
                'selected_mission_feasible': bool(solve_info.get('selected_mission_feasible', False)),
                'continuous_global_proof': bool(solve_info.get('continuous_global_proof', False)),
                'certificate_scope': str(solve_info.get('certificate_scope', '')),
                'candidates_evaluated': int(solve_info.get('candidates_evaluated', 0)),
                'iterations': int(solve_info.get('nit', 0)),
                'objective': float(solve_info.get('fun', float('nan'))),
            }
        )
        v_seq = expand_ctrl(u_seq)

        segments = []
        t_utc = t0_utc
        s_km = float(s0_km)
        z = float(z0)
        Tb = float(Tb0)
        for idx_seg, v_k in enumerate(v_seq):
            t_utc, z, Tb, _ = step_wait(t_utc, z, Tb, s_km)
            ds_step_km = min(float(ds_seq[idx_seg]), max(0.0, race_km - s_km))
            if ds_step_km <= 1.0e-9:
                break
            v_k = float(np.clip(v_k, 0.0, v_max_kmh))
            vmax_local = get_profile_val(speed_profile, s_km, 'v_max_kmh', v_max_kmh)
            if vmax_local >= v_min_solver:
                v_k = max(v_min_solver, min(v_k, vmax_local))
            else:
                v_k = max(0.0, min(v_k, vmax_local))
            dt_travel = ds_step_km / max(v_k, 1.0e-3) * 3600.0
            segments.append(
                {
                    'v_kmh': v_k,
                    'dt_sec': float(dt_travel),
                    'ds_km': ds_step_km,
                    's_start_km': float(s_km),
                    's_end_km': float(s_km + ds_step_km),
                }
            )
            t_utc = t_utc + timedelta(seconds=dt_travel)
            s_km += ds_step_km
        v0 = float(segments[0]['v_kmh']) if segments else v0_kmh
        return v0, segments, u_seq, ctrl_s_abs

    def propagate_execution_step(
        cmd_kmh,
        z0,
        Tb0,
        s0_km,
        env,
        *,
        force_stop=False,
        race_distance_km=None,
        max_elapsed_sec=None,
        env_provider=None,
    ):
        nonlocal exec_sim_time_sec, exec_polarization_v, exec_target_kmh, v_exec
        slope_pct = float(env['slope_pct'])
        headwind_ms = float(env['headwind_ms'])
        step_sec = max(1.0e-6, float(args.dt))
        if max_elapsed_sec is not None:
            step_sec = min(step_sec, max(1.0e-6, float(max_elapsed_sec)))
        cmd_kmh = float(np.clip(cmd_kmh, 0.0, v_max_kmh))
        if race_distance_km is not None and s0_km >= (float(race_distance_km) - DISTANCE_EPS_KM):
            return z0, Tb0, float(race_distance_km), {
                'elapsed_sec': 0.0,
                'v_exec_kmh': 0.0,
                'v_exec_target_kmh': 0.0,
                'v_exec_ms': 0.0,
                'out': {},
                'forces': {},
                'substeps': [],
            }
        out_metric_keys = (
            'P_pv_raw', 'P_pv_unlimited', 'P_pv_limit_loss', 'P_pv',
            'eta_panel', 'eta_mppt', 'P_aux',
            'P_road_load', 'P_inertia', 'P_mech', 'P_mech_wheel', 'P_dc_to_drv', 'P_reg_to_dc',
            'P_pack', 'I', 'V', 'OCV', 'Rint', 'Rline', 'Rpolarization',
            'polarization_v', 'polarization_tau_sec', 'Rtotal', 'Rsteady',
            'iv_discriminant', 'eta_charge', 'losses_int', 'losses_rint', 'losses_line', 'losses_polarization',
            'eff_drv', 'eff_reg', 'torque_drive_nm', 'torque_regen_nm',
            'omega_motor_radps', 'omega_wheel_radps',
        )
        force_metric_keys = (
            'F_aero', 'F_roll', 'F_grade', 'F_total', 'theta',
            'v_rel_ms', 'normal_force_n', 'Crr_eff', 'slope_scaled_pct',
        )

        if exec_model_enabled:
            if force_stop or cmd_kmh <= 0.1:
                exec_delay_queue.clear()
                exec_delay_queue.append((exec_sim_time_sec, 0.0))
            else:
                exec_delay_queue.append((exec_sim_time_sec + exec_reaction_delay_sec, cmd_kmh))

        z = float(z0)
        Tb = float(Tb0)
        s = float(s0_km)
        remaining = step_sec
        elapsed_sec = 0.0
        sum_v_exec_dt = 0.0
        sum_v_target_dt = 0.0
        sum_metrics = {key: 0.0 for key in out_metric_keys + force_metric_keys}
        substeps = []

        while remaining > 1.0e-9:
            if race_distance_km is not None and s >= (float(race_distance_km) - DISTANCE_EPS_KM):
                s = float(race_distance_km)
                break
            dt_sub = min(exec_inner_dt_sec, remaining)
            v_previous_kmh = float(v_exec)
            if exec_model_enabled:
                while exec_delay_queue and float(exec_delay_queue[0][0]) <= exec_sim_time_sec + 1.0e-9:
                    _, delayed_cmd = exec_delay_queue.popleft()
                    exec_target_kmh = float(np.clip(delayed_cmd, 0.0, v_max_kmh))
                v_exec, dt_sub = advance_rate_limiter_to_distance_boundary(
                    exec_limiter,
                    exec_target_kmh,
                    start_time_sec=exec_sim_time_sec,
                    step_sec=dt_sub,
                    s0_km=s,
                    distance_limit_km=race_distance_km,
                )
                v_exec, stop_snapped = snap_execution_stop_speed_kmh(
                    v_exec,
                    exec_target_kmh,
                    stop_requested=bool(force_stop or cmd_kmh <= 0.1),
                    deadband_kmh=exec_deadband_kmh,
                    quantize_step_kmh=exec_quantize_step_kmh,
                )
                if stop_snapped:
                    exec_limiter.reset(0.0, now=exec_sim_time_sec + dt_sub)
            else:
                exec_target_kmh = float(cmd_kmh)
                v_exec = float(cmd_kmh)
                dt_sub = limit_step_duration_to_distance(dt_sub, v_exec, s, race_distance_km)
            if dt_sub <= 1.0e-9:
                if race_distance_km is not None:
                    s = min(float(race_distance_km), float(s))
                break
            env_sub = env_provider(elapsed_sec, s) if env_provider is not None else env
            slope_pct = float(env_sub['slope_pct'])
            headwind_ms = float(env_sub['headwind_ms'])
            v_ms = v_exec / 3.6
            v_previous_ms = v_previous_kmh / 3.6
            acceleration_ms2 = (v_ms - v_previous_ms) / max(dt_sub, 1.0e-9)
            kinetic_delta_j = 0.5 * model.p.m * (v_ms * v_ms - v_previous_ms * v_previous_ms)
            inertial_power_w = kinetic_delta_j / max(dt_sub, 1.0e-9)
            z_before = float(z)
            Tb_before = float(Tb)
            s_before = float(s)
            out = model.electrical_balance(
                v_ms,
                slope_pct,
                z,
                Tb,
                env_sub['G_poa'],
                env_sub['Tcell_C'],
                headwind_ms=headwind_ms,
                aux_power_w=env_sub.get('aux_power_w'),
                inertial_power_w=inertial_power_w,
                ambient_temp_c=env_sub.get('Tamb_C'),
                elevation_m=env_sub.get('elevation_m', 0.0),
                battery_polarization_v=exec_polarization_v,
            )
            loss_int = float(out['losses_int'])
            forces = model.resistive_forces(
                v_ms, slope_pct, headwind_ms=headwind_ms,
                ambient_temp_c=env_sub.get('Tamb_C'), elevation_m=env_sub.get('elevation_m', 0.0),
            )
            z = model.soc_step(
                z,
                float(out['P_pack']),
                dt_sub,
                current_a=float(out['I']),
                Tbat_C=Tb,
            )
            r1_ohm = float(model.R_polarization(Tb_before, z_before))
            tau_sec = float(model.polarization_tau(Tb_before, z_before))
            alpha_polarization = math.exp(-dt_sub / max(tau_sec, 1.0e-9))
            exec_polarization_v = float(
                alpha_polarization * exec_polarization_v
                + (1.0 - alpha_polarization) * r1_ohm * float(out['I'])
            )
            Tb = Tb + (dt_sub / 1800.0) * (env_sub['Tamb_C'] - Tb) + (loss_int * dt_sub) / 50000.0
            z = float(np.clip(z, model.p.soc_min, model.p.soc_max))
            Tb = float(np.clip(Tb, model.p.T_min, model.p.T_max))
            s += v_exec * (dt_sub / 3600.0)
            if race_distance_km is not None:
                race_distance = float(race_distance_km)
                s = race_distance if s >= race_distance - DISTANCE_EPS_KM else min(race_distance, float(s))
            elapsed_sec += dt_sub
            sum_v_exec_dt += v_exec * dt_sub
            sum_v_target_dt += exec_target_kmh * dt_sub
            for key in out_metric_keys:
                sum_metrics[key] += float(out.get(key, 0.0)) * dt_sub
            for key in force_metric_keys:
                sum_metrics[key] += float(forces.get(key, 0.0)) * dt_sub
            substeps.append({
                'elapsed_from_step_sec': float(elapsed_sec - dt_sub),
                'dt_sec': float(dt_sub),
                'z_start': z_before,
                'z_end': float(z),
                'Tb_start': Tb_before,
                'Tb_end': float(Tb),
                's_start_km': s_before,
                's_end_km': float(s),
                'v_cmd_kmh': float(cmd_kmh),
                'v_exec_kmh': float(v_exec),
                'v_exec_previous_kmh': float(v_previous_kmh),
                'v_exec_target_kmh': float(exec_target_kmh),
                'acceleration_ms2': float(acceleration_ms2),
                'out': dict(out),
                'forces': dict(forces),
                'env': dict(env_sub),
            })
            exec_sim_time_sec += dt_sub
            remaining -= dt_sub

        denom = max(elapsed_sec, 1.0e-9)
        avg_out = {key: float(sum_metrics[key] / denom) for key in out_metric_keys}
        avg_forces = {key: float(sum_metrics[key] / denom) for key in force_metric_keys}
        return z, Tb, s, {
            'elapsed_sec': float(elapsed_sec),
            'v_exec_kmh': float(sum_v_exec_dt / denom),
            'v_exec_target_kmh': float(sum_v_target_dt / denom),
            'v_exec_ms': float((sum_v_exec_dt / denom) / 3.6),
            'out': avg_out,
            'forces': avg_forces,
            'substeps': substeps,
        }

    def write_execution_detail(
        substep,
        outer_time_utc,
        *,
        drive_now,
        hard_stop,
        upper_speed_cmd_kmh,
        speed_safety_override_active,
        soc_guard_intervened,
        plan_id,
        outer_step_index,
        outer_step_dt_sec,
        outer_boundary_reason,
    ):
        nonlocal lower_command_index, detail_min_soc
        nonlocal soc_guard_intervention_rows, soc_guard_intervention_sec
        dt_sub = float(substep['dt_sec'])
        step_time_utc = outer_time_utc + timedelta(seconds=float(substep['elapsed_from_step_sec']))
        step_end_utc = step_time_utc + timedelta(seconds=dt_sub)
        out_sub = substep['out']
        forces_sub = substep['forces']
        env_sub = substep['env']
        z_start = float(substep['z_start'])
        z_end = float(substep['z_end'])
        s_start = float(substep['s_start_km'])
        s_end = float(substep['s_end_km'])
        v_cmd_sub = float(substep['v_cmd_kmh'])
        v_exec_sub = float(substep['v_exec_kmh'])
        v_exec_previous_sub = float(substep.get('v_exec_previous_kmh', v_exec_sub))
        v_target_sub = float(substep['v_exec_target_kmh'])
        v_exec_ms_sub = v_exec_sub / 3.6
        acceleration_ms2_sub = float(substep.get('acceleration_ms2', 0.0))

        energy_fields = {}
        for power_key in energy_power_keys:
            label = power_key[2:] if power_key.startswith('P_') else power_key
            value_wh = float(out_sub.get(power_key, 0.0)) * dt_sub / 3600.0
            cumulative_energy_wh[power_key] += value_wh
            energy_fields[f'E_{label}_step_Wh'] = value_wh
            energy_fields[f'E_{label}_cumulative_Wh'] = cumulative_energy_wh[power_key]

        lower_command_index += 1
        if soc_guard_intervened:
            soc_guard_intervention_rows += 1
            soc_guard_intervention_sec += dt_sub
        detail_min_soc = min(detail_min_soc, z_start, z_end)
        detail_tracking_errors.append(abs(v_cmd_sub - v_exec_sub))
        torque_drive_nm = float(out_sub.get('torque_drive_nm', 0.0))
        row = {
            'lower_command_index': int(lower_command_index),
            'outer_step_index': int(outer_step_index),
            'time_utc': step_time_utc.isoformat(),
            'time_end_utc': step_end_utc.isoformat(),
            'time_local': step_time_utc.astimezone(detail_local_tz).isoformat(),
            'step_dt_sec': dt_sub,
            'detail_target_dt_sec': detail_interval_sec,
            'detail_step_kind': (
                'lower_command_cycle'
                if abs(dt_sub - detail_interval_sec) <= 1.0e-9
                else 'boundary_remainder'
            ),
            'lower_command_rate_hz': 1.0 / max(dt_sub, 1.0e-9),
            'outer_step_requested_dt_sec': float(args.dt),
            'outer_step_actual_dt_sec': float(outer_step_dt_sec),
            'outer_step_boundary_reason': str(outer_boundary_reason or 'planner_step_complete'),
            'is_drive_window': bool(drive_now),
            'is_forced_stop': bool(hard_stop),
            'plan_id': int(plan_id),
            's_km': s_start,
            's_end_km': s_end,
            'ds_step_km': s_end - s_start,
            'upper_speed_cmd_kmh': float(upper_speed_cmd_kmh),
            'speed_safety_override_active': bool(speed_safety_override_active),
            'soc_guard_intervened': bool(soc_guard_intervened),
            'lower_reference_target_kmh': v_target_sub,
            'lower_speed_cmd_kmh': v_exec_sub,
            'v_cmd_kmh': v_cmd_sub,
            'v_exec_kmh': v_exec_sub,
            'v_exec_previous_kmh': v_exec_previous_sub,
            'v_exec_target_kmh': v_target_sub,
            'v_cmd_ms': v_cmd_sub / 3.6,
            'v_exec_ms': v_exec_ms_sub,
            'acceleration_ms2': acceleration_ms2_sub,
            'soc': z_start,
            'soc_end': z_end,
            'usable_battery_start_Wh': max(0.0, (z_start - model.p.soc_min) * model.p.E_nom_Wh),
            'usable_battery_end_Wh': max(0.0, (z_end - model.p.soc_min) * model.p.E_nom_Wh),
            'battery_energy_used_step_Wh': float(out_sub.get('P_pack', 0.0)) * dt_sub / 3600.0,
            'battery_charge_used_step_Ah': (z_start - z_end) * float(model.p.Q_nom_Ah),
            'soc_state_definition': 'charge' if float(model.p.Q_nom_Ah) > 0.0 else 'energy',
            'Tb_C': float(substep['Tb_start']),
            'Tb_end_C': float(substep['Tb_end']),
            'slope_pct': float(env_sub.get('slope_pct', 0.0)),
            'slope_scaled_pct': float(forces_sub.get('slope_scaled_pct', env_sub.get('slope_pct', 0.0))),
            'headwind_ms': float(env_sub.get('headwind_ms', 0.0)),
            'v_rel_ms': float(forces_sub.get('v_rel_ms', v_exec_ms_sub + env_sub.get('headwind_ms', 0.0))),
            'G_raw': float(env_sub.get('G_raw', env_sub.get('G_poa', 0.0))),
            'G_drive_poa': float(env_sub.get('G_drive_poa', env_sub.get('G_raw', 0.0))),
            'G_stop_poa': float(env_sub.get('G_stop_poa', env_sub.get('G_raw', 0.0))),
            'G_control_stop_poa': float(env_sub.get('G_control_stop_poa', env_sub.get('G_raw', 0.0))),
            'G_poa': float(env_sub.get('G_poa', 0.0)),
            'Tamb_C': float(env_sub.get('Tamb_C', 30.0)),
            'Tcell_drive_C': float(env_sub.get('Tcell_drive_C', env_sub.get('Tcell_C', 40.0))),
            'Tcell_stop_C': float(env_sub.get('Tcell_stop_C', env_sub.get('Tcell_C', 40.0))),
            'Tcell_control_stop_C': float(env_sub.get('Tcell_control_stop_C', env_sub.get('Tcell_C', 40.0))),
            'Tcell_C': float(env_sub.get('Tcell_C', 40.0)),
            'panel_stop_mode': str(env_sub.get('panel_stop_mode', 'drive')),
            'P_pv_raw': float(out_sub.get('P_pv_raw', 0.0)),
            'P_pv_unlimited': float(out_sub.get('P_pv_unlimited', out_sub.get('P_pv', 0.0))),
            'P_pv_limit_loss': float(out_sub.get('P_pv_limit_loss', 0.0)),
            'eta_panel': float(out_sub.get('eta_panel', 0.0)),
            'eta_mppt': float(out_sub.get('eta_mppt', 0.0)),
            'P_pv': float(out_sub.get('P_pv', 0.0)),
            'P_solar_w': float(out_sub.get('P_pv', 0.0)),
            'P_aux': float(out_sub.get('P_aux', 0.0)),
            'P_road_load': float(out_sub.get('P_road_load', 0.0)),
            'P_inertia': float(out_sub.get('P_inertia', 0.0)),
            'P_mech': float(out_sub.get('P_mech', 0.0)),
            'P_mech_wheel': float(out_sub.get('P_mech_wheel', 0.0)),
            'P_dc_to_drv': float(out_sub.get('P_dc_to_drv', 0.0)),
            'P_reg_to_dc': float(out_sub.get('P_reg_to_dc', 0.0)),
            'P_pack': float(out_sub.get('P_pack', 0.0)),
            'P_vehicle_load_w': (
                float(out_sub.get('P_dc_to_drv', 0.0))
                - float(out_sub.get('P_reg_to_dc', 0.0))
                + float(out_sub.get('P_aux', 0.0))
            ),
            'P_net_battery_w': float(out_sub.get('P_pack', 0.0)),
            'P_battery_terminal': float(out_sub.get('I', 0.0)) * float(out_sub.get('V', 0.0)),
            'power_balance_residual_W': float(out_sub.get('P_pack', 0.0)) - float(out_sub.get('I', 0.0)) * float(out_sub.get('V', 0.0)),
            'I': float(out_sub.get('I', 0.0)),
            'V': float(out_sub.get('V', 0.0)),
            'OCV': float(out_sub.get('OCV', 0.0)),
            'Rint': float(out_sub.get('Rint', 0.0)),
            'Rline': float(out_sub.get('Rline', 0.0)),
            'Rpolarization': float(out_sub.get('Rpolarization', 0.0)),
            'battery_polarization_v': float(out_sub.get('polarization_v', 0.0)),
            'battery_polarization_tau_sec': float(out_sub.get('polarization_tau_sec', 0.0)),
            'Rtotal': float(out_sub.get('Rtotal', 0.0)),
            'Rsteady': float(out_sub.get('Rsteady', out_sub.get('Rtotal', 0.0))),
            'iv_discriminant': float(out_sub.get('iv_discriminant', 0.0)),
            'eta_charge': float(out_sub.get('eta_charge', 1.0)),
            'losses_int': float(out_sub.get('losses_int', 0.0)),
            'losses_rint': float(out_sub.get('losses_rint', 0.0)),
            'losses_line': float(out_sub.get('losses_line', 0.0)),
            'losses_polarization': float(out_sub.get('losses_polarization', 0.0)),
            'eff_drv': float(out_sub.get('eff_drv', 0.0)),
            'eff_reg': float(out_sub.get('eff_reg', 0.0)),
            'torque_drive_nm': torque_drive_nm,
            'torque_regen_nm': float(out_sub.get('torque_regen_nm', 0.0)),
            'omega_motor_radps': float(out_sub.get('omega_motor_radps', 0.0)),
            'omega_wheel_radps': float(out_sub.get('omega_wheel_radps', 0.0)),
            'drive_mode_selected': model.select_drive_mode(v_exec_ms_sub, torque_drive_nm),
            'F_aero': float(forces_sub.get('F_aero', 0.0)),
            'F_roll': float(forces_sub.get('F_roll', 0.0)),
            'F_grade': float(forces_sub.get('F_grade', 0.0)),
            'F_total': float(forces_sub.get('F_total', 0.0)),
            'normal_force_n': float(forces_sub.get('normal_force_n', 0.0)),
            'theta_rad': float(forces_sub.get('theta', 0.0)),
            'Crr_eff': float(forces_sub.get('Crr_eff', model.p.Crr)),
            'elevation_m': float(env_sub.get('elevation_m', 0.0)),
            'air_density_kgm3': float(forces_sub.get('air_density_kgm3', model.p.rho)),
        }
        row.update(energy_fields)
        row.update(detail_static)
        detail_stream.write(row)
        return row

    while s_km < race_km and forecast_has_coverage(sim_t):
        k = time_to_index(sim_t)
        if k % 20 == 0:
            sim_log(f"loop progress: k={k} s_km={s_km:.1f} soc={z:.3f} sim_t={sim_t.isoformat()}")
        v_prev_cmd = float(v_cmd)
        # build horizon data
        data = []
        for j in range(max(1, args.horizon_steps)):
            t_j = sim_t + timedelta(seconds=j * args.dt)
            drive_gain = True
            if schedule is not None:
                limits = schedule.speed_limits(t_j)
                if limits is not None and limits[1] <= 0.0:
                    drive_gain = False
            env_j = forecast_at_time(t_j, s_km, drive=drive_gain)
            data.append(dict(
                G_raw=float(env_j.get('G_raw', 0.0)),
                G_poa=float(env_j.get('G_poa', 0.0)),
                Tcell_C=float(env_j.get('Tcell_C', 40.0)),
                slope_pct=get_profile_val(route_profile, s_km, 'slope_pct', 0.0),
                Tamb_C=float(env_j.get('Tamb_C', 30.0)),
                headwind_ms=float(env_j.get('headwind_ms', 0.0)),
                elevation_m=float(env_j.get('elevation_m', 0.0)),
            ))

        ref_v_cmd = reference_speed_command(sim_t, s_km)
        if ref_v_cmd is not None:
            v_cmd = float(ref_v_cmd)
        elif upper_mode == 'distance':
            control_stop_state_now = bool(
                stop_timer > 0.0
                or (
                    next_stop_idx < len(stop_queue)
                    and s_km
                    >= float(stop_queue[next_stop_idx].get('s_km', race_km))
                    - DISTANCE_EPS_KM
                )
            )
            need_plan = plan_segments is None
            if not need_plan and upper_replan_km > 0.0 and (s_km - last_plan_s_km) >= upper_replan_km:
                need_plan = True
            if not need_plan and upper_replan_sec > 0.0:
                if (sim_t - last_plan_time).total_seconds() >= upper_replan_sec:
                    need_plan = True
            if (
                not need_plan
                and upper_replan_soc_delta > 0.0
                and abs(float(z) - last_plan_soc) >= upper_replan_soc_delta
            ):
                need_plan = True
            if (
                not need_plan
                and upper_replan_tb_delta_c > 0.0
                and abs(float(Tb) - last_plan_tb_c) >= upper_replan_tb_delta_c
            ):
                need_plan = True
            if (
                not need_plan
                and upper_replan_on_stop_transition
                and bool(last_plan_control_stop)
                and not control_stop_state_now
            ):
                need_plan = True
            last_plan_control_stop = control_stop_state_now
            if not need_plan and plan_segments is not None:
                idx = plan_segment_index(plan_segments, s_km)
                if idx < 0 or s_km >= float(plan_segments[-1].get('s_end_km', s_km)):
                    need_plan = True
            if (
                need_plan
                and schedule is not None
                and plan_segments is not None
                and not schedule.is_drive_time(sim_t)
                and s_km < float(plan_segments[-1].get('s_end_km', s_km))
            ):
                need_plan = False
            if need_plan:
                v_cmd, plan_segments, last_upper_ctrl, last_upper_ctrl_s_km = mpc_solve_distance(
                    sim_t,
                    s_km,
                    z,
                    Tb,
                    v_cmd,
                    v_init=last_upper_ctrl,
                    v_init_s_km=last_upper_ctrl_s_km,
                )
                plan_s0_km = float(s_km)
                last_plan_s_km = float(s_km)
                last_plan_time = sim_t
                last_plan_soc = float(z)
                last_plan_tb_c = float(Tb)
                plan_id += 1
                if plan_segments is not None:
                    for idx, seg in enumerate(plan_segments):
                        plan_log.append([
                            sim_t.isoformat(),
                            plan_id,
                            s_km,
                            idx,
                            float(seg.get('s_end_km', s_km)),
                            float(seg['v_kmh']),
                            float(seg['dt_sec']),
                        ])
            if plan_segments is not None:
                idx = plan_segment_index(plan_segments, s_km)
                if idx >= 0:
                    v_cmd = float(plan_segments[idx]['v_kmh'])
        else:
            v_cmd = mpc_solve(
                model, data, z, Tb, s_km, v_cmd, v_max_kmh, term_soc_min,
                w_dv, w_dv_limit, dv_max_kmhps, w_T, w_speed_limit, w_current, speed_profile,
                soc_target, soc_band, w_soc_target, w_soc_band, schedule, soc_day_end_max, w_soc_day_max,
                soc_finish_target, soc_finish_tol, w_soc_progress, w_soc_terminal, race_km,
                soc_day_end_target, soc_day_end_tol, w_soc_day_track
            )

        upper_speed_cmd_kmh = float(v_cmd)

        # schedule-based clamp
        hard_stop = False
        vmax_profile_now = get_profile_val(speed_profile, s_km, 'v_max_kmh', v_max_kmh)
        execution_vmin_kmh = max(0.1, float(upper_vmin_kmh))
        if vmax_profile_now >= execution_vmin_kmh:
            v_cmd = max(execution_vmin_kmh, min(v_cmd, vmax_profile_now))
        else:
            v_cmd = max(0.0, min(v_cmd, vmax_profile_now))
        if schedule is not None:
            limits = schedule.speed_limits(sim_t)
            if limits is not None:
                vmin_kmh, vmax_kmh = limits
                v_cmd = max(vmin_kmh, min(vmax_kmh, v_cmd))
                if vmax_kmh <= 0.0:
                    hard_stop = True
        drive_now = schedule.is_drive_time(sim_t) if schedule is not None else True
        data[0]['aux_power_w'] = model.scheduled_auxiliary_power(
            is_driving=drive_now,
            irradiance_wm2=data[0].get('G_poa', 0.0),
        )
        if drive_now and not prev_drive:
            day_start_soc = float(z)
            day_start_time = sim_t
        prev_drive = drive_now

        # energy budget speed cap to avoid mid-day depletion
        if args.energy_budget:
            limits = schedule.speed_limits(sim_t) if schedule is not None else None
            if limits is not None and limits[1] > 0.0:
                E_pv, t_remain = remaining_day_budget(sim_t, k)
                if t_remain and t_remain > 0.0:
                    E_batt = max(0.0, (z - model.p.soc_min) * model.p.E_nom_Wh)
                    P_allow = (E_batt + E_pv) * 3600.0 / t_remain
                    v_budget = budget_speed_limit(P_allow, data[0])
                    if v_budget is not None:
                        v_cmd = min(v_cmd, v_budget)

        # control stop dwell
        if next_stop_idx < len(stop_queue) and s_km >= float(stop_queue[next_stop_idx].get('s_km', 0.0)):
            stop_item = stop_queue[next_stop_idx]
            open_utc = parse_utc_arg(stop_item.get('window_open_utc', ''))
            open_wait_sec = (
                max(0.0, (open_utc - sim_t).total_seconds())
                if open_utc is not None
                else 0.0
            )
            stop_timer = max(
                stop_timer,
                open_wait_sec + float(stop_item.get('dwell_sec', 1800.0)),
            )
            next_stop_idx += 1
        control_stop_active = stop_timer > 0.0
        if control_stop_active:
            last_plan_control_stop = True
        if control_stop_active:
            v_cmd = 0.0
            hard_stop = True

        speed_before_soc_guard_kmh = float(v_cmd)
        v_cmd = soc_guard_speed(model, v_cmd, z, Tb, s_km, data[0], route_profile, soc_guard_mode, soc_guard_margin)
        soc_guard_intervened = abs(float(v_cmd) - speed_before_soc_guard_kmh) > 1.0e-9
        if (
            execution_soc_trajectory_guard_enabled
            and (not hard_stop)
            and drive_now
            and soc_finish_target > 0.0
        ):
            prog_total = max(0.0, min(1.0, drive_time_elapsed / total_drive_sec))
            soc_line_total = soc_start_global + (soc_finish_target - soc_start_global) * prog_total
            v_cmd = soc_day_guard_speed(model, v_cmd, z, Tb, s_km, data[0], route_profile, soc_line_total, soc_finish_tol)
        if (
            execution_soc_trajectory_guard_enabled
            and (not hard_stop)
            and drive_now
            and soc_day_end_target > 0.0
        ):
            win = schedule.current_drive_window(sim_t) if schedule is not None else None
            if win is not None:
                win_start, win_end = win
                if win_end > win_start:
                    prog = (sim_t - win_start).total_seconds() / (win_end - win_start).total_seconds()
                    prog = max(0.0, min(1.0, prog))
                    z0_line = day_start_soc if day_start_soc is not None else z
                    soc_line = z0_line + (soc_day_end_target - z0_line) * prog
                    v_cmd = soc_day_guard_speed(model, v_cmd, z, Tb, s_km, data[0], route_profile, soc_line, soc_day_end_tol)
        if hard_stop:
            v_cmd = 0.0
        speed_safety_override_active = abs(float(v_cmd) - upper_speed_cmd_kmh) > 1.0e-9

        # Apply POA gain based on actual stop/drive state
        if schedule is not None:
            limits = schedule.speed_limits(sim_t)
            if limits is not None and limits[1] <= 0.0:
                apply_stop_poa(data[0], control_stop=False)
        if stop_timer > 0.0:
            apply_stop_poa(data[0], control_stop=True)
        elif v_cmd <= 0.1 and drive_now:
            # A short unscheduled halt does not provide time for array tilting.
            apply_stop_poa(data[0], control_stop=True)

        s_step_km = float(s_km)
        z_step = float(z)
        Tb_step = float(Tb)
        execution_distance_limit_km = float(race_km)
        execution_distance_boundary_reason = 'race_finish'
        if plan_segments is not None:
            active_plan_idx = plan_segment_index(plan_segments, s_km)
            if active_plan_idx >= 0:
                active_plan_end_km = float(plan_segments[active_plan_idx].get('s_end_km', race_km))
                if active_plan_end_km > s_km + 1.0e-9:
                    if active_plan_end_km < execution_distance_limit_km:
                        execution_distance_limit_km = active_plan_end_km
                        execution_distance_boundary_reason = 'upper_plan_segment_end'
        if next_stop_idx < len(stop_queue):
            next_stop_km = float(stop_queue[next_stop_idx].get('s_km', race_km))
            if next_stop_km > s_km + 1.0e-9:
                if next_stop_km < execution_distance_limit_km:
                    execution_distance_limit_km = next_stop_km
                    execution_distance_boundary_reason = 'control_stop_arrival'
        execution_time_limit_sec = float(args.dt)
        execution_time_boundary_reason = 'planner_step_complete'
        if control_stop_active:
            stop_limit_sec = max(1.0e-6, float(stop_timer))
            if stop_limit_sec < execution_time_limit_sec:
                execution_time_limit_sec = stop_limit_sec
                execution_time_boundary_reason = 'control_stop_dwell_end'
        if drive_now and schedule is not None:
            current_window = schedule.current_drive_window(sim_t)
            if current_window is not None:
                window_limit_sec = max(1.0e-6, (current_window[1] - sim_t).total_seconds())
                if window_limit_sec < execution_time_limit_sec:
                    execution_time_limit_sec = window_limit_sec
                    execution_time_boundary_reason = 'drive_window_end'
        elif schedule is not None:
            next_drive_start = schedule.next_drive_start(sim_t)
            window_limit_sec = max(1.0e-6, (next_drive_start - sim_t).total_seconds())
            if window_limit_sec < execution_time_limit_sec:
                execution_time_limit_sec = window_limit_sec
                execution_time_boundary_reason = 'drive_window_start'
        def execution_env_provider(elapsed_from_step_sec, s_query_km):
            sub_time = sim_t + timedelta(seconds=float(elapsed_from_step_sec))
            sub_drive = schedule.is_drive_time(sub_time) if schedule is not None else True
            env_sub = forecast_at_time(sub_time, s_query_km, drive=sub_drive)
            env_sub['slope_pct'] = get_profile_val(route_profile, s_query_km, 'slope_pct', 0.0)
            env_sub['aux_power_w'] = model.scheduled_auxiliary_power(
                is_driving=sub_drive,
                irradiance_wm2=env_sub.get('G_poa', 0.0),
            )
            if stop_timer > 0.0:
                apply_stop_poa(env_sub, control_stop=True)
            elif (hard_stop or v_cmd <= 0.1) and sub_drive:
                apply_stop_poa(env_sub, control_stop=True)
            return env_sub

        z, Tb, s_km, exec_metrics = propagate_execution_step(
            v_cmd,
            z,
            Tb,
            s_km,
            data[0],
            force_stop=hard_stop,
            race_distance_km=execution_distance_limit_km,
            max_elapsed_sec=execution_time_limit_sec,
            env_provider=execution_env_provider,
        )
        step_elapsed_sec = float(max(exec_metrics.get('elapsed_sec', args.dt), 0.0))
        outer_boundary_reason = 'planner_step_complete'
        if step_elapsed_sec + 1.0e-9 < float(args.dt):
            reached_distance_boundary = abs(float(s_km) - float(execution_distance_limit_km)) <= 1.0e-6
            reached_time_boundary = abs(step_elapsed_sec - float(execution_time_limit_sec)) <= 1.0e-6
            if reached_distance_boundary:
                outer_boundary_reason = execution_distance_boundary_reason
            elif reached_time_boundary:
                outer_boundary_reason = execution_time_boundary_reason
            else:
                outer_boundary_reason = 'integration_boundary_remainder'
        if control_stop_active:
            stop_timer = max(0.0, float(stop_timer) - step_elapsed_sec)
        s_km = min(float(s_km), float(race_km))
        if drive_now:
            drive_time_elapsed += step_elapsed_sec
        sim_elapsed_sec += step_elapsed_sec
        out = exec_metrics['out']
        forces = exec_metrics['forces']
        v_exec_step_kmh = float(exec_metrics['v_exec_kmh'])
        v_exec_target_step_kmh = float(exec_metrics['v_exec_target_kmh'])
        v_exec_step_ms = float(exec_metrics['v_exec_ms'])
        last_detail_row = None
        for substep in exec_metrics.get('substeps', []):
            last_detail_row = write_execution_detail(
                substep,
                sim_t,
                drive_now=drive_now,
                hard_stop=hard_stop,
                upper_speed_cmd_kmh=upper_speed_cmd_kmh,
                speed_safety_override_active=speed_safety_override_active,
                soc_guard_intervened=soc_guard_intervened,
                plan_id=plan_id,
                outer_step_index=len(log) + 1,
                outer_step_dt_sec=step_elapsed_sec,
                outer_boundary_reason=outer_boundary_reason,
            )
        if last_detail_row is not None:
            # Keep only one row per outer planner step for the lightweight HTML report.
            detail_log.append(last_detail_row)

        log.append([
            sim_t.isoformat(),
            (sim_t + timedelta(seconds=step_elapsed_sec)).isoformat(),
            float(args.dt),
            step_elapsed_sec,
            outer_boundary_reason,
            'end_of_outer_step',
            s_km,
            v_cmd,
            v_exec_step_kmh,
            z,
            Tb,
            data[0]['G_poa'],
            data[0]['Tamb_C'],
            data[0]['headwind_ms'],
        ])
        # plan_log is appended only when a new plan is generated
        sim_t += timedelta(seconds=step_elapsed_sec)

        if s_km >= (race_km - DISTANCE_EPS_KM):
            s_km = float(race_km)
            break

    t_end = time.perf_counter()
    ensure_parent_dir(args.out_csv)
    out_df = pd.DataFrame(
        log,
        columns=[
            'time_utc',
            'time_end_utc',
            'outer_step_requested_dt_sec',
            'outer_step_actual_dt_sec',
            'outer_step_boundary_reason',
            'state_sample_semantics',
            's_km',
            'v_cmd_kmh',
            'v_exec_kmh',
            'soc',
            'Tb_C',
            'G_poa',
            'Tamb_C',
            'headwind_ms',
        ],
    )
    tzname = str(args.forecast_time_tz or 'UTC')
    try:
        local_tz = ZoneInfo(tzname) if tzname.upper() != 'UTC' else ZoneInfo('UTC')
        out_df['time_local'] = pd.to_datetime(
            out_df['time_utc'], format='mixed', utc=True, errors='coerce'
        ).dt.tz_convert(local_tz)
    except Exception:
        pass
    out_df.to_csv(args.out_csv, index=False)
    detail_stream.close()
    if detail_log:
        detail_df = pd.DataFrame(detail_log)
    else:
        detail_df = pd.DataFrame()
    if upper_mode == 'distance':
        plan_csv = args.out_plan_csv or args.out_csv.replace('.csv', '_upper_plan.csv')
        plan_df = pd.DataFrame(
            plan_log,
            columns=['time_utc', 'plan_id', 's_km', 'plan_idx', 'plan_s_km', 'plan_v_kmh', 'plan_dt_sec'],
        )
        try:
            tzname = str(args.forecast_time_tz or 'UTC')
            local_tz = ZoneInfo(tzname) if tzname.upper() != 'UTC' else ZoneInfo('UTC')
            plan_df['time_local'] = pd.to_datetime(
                plan_df['time_utc'], format='mixed', utc=True, errors='coerce'
            ).dt.tz_convert(local_tz)
        except Exception:
            pass
        ensure_parent_dir(plan_csv)
        plan_df.to_csv(plan_csv, index=False)
    else:
        plan_csv = args.out_plan_csv or args.out_csv.replace('.csv', '_upper_plan.csv')

    if args.resolved_yaml:
        ensure_parent_dir(args.resolved_yaml)
        resolved_payload = _deep_copy_cfg(cfg)
        meta_cfg = resolved_payload.setdefault('meta', {})
        if isinstance(meta_cfg, dict):
            meta_cfg['sim_generated_utc'] = datetime.now(timezone.utc).isoformat()
            meta_cfg['sim_output_tag'] = getattr(args, 'output_tag', '')
            meta_cfg['workspace_revision'] = source_revision
        sim_cfg = resolved_payload.setdefault('simulation', {})
        if isinstance(sim_cfg, dict):
            sim_cfg['resolved_out_csv'] = args.out_csv
            sim_cfg['resolved_out_detail_csv'] = detail_csv
            sim_cfg['resolved_out_plan_csv'] = plan_csv
            sim_cfg['resolved_report_html'] = args.report_html
            sim_cfg['resolved_summary_json'] = args.summary_json
        if applied_overrides:
            resolved_payload['simulation_overrides'] = applied_overrides
        with open(args.resolved_yaml, 'w', encoding='utf-8') as f:
            yaml.safe_dump(resolved_payload, f, sort_keys=False, allow_unicode=True)

    finish_reached = bool(s_km >= (race_km - DISTANCE_EPS_KM))
    elapsed_hours = sim_elapsed_sec / 3600.0 if log else 0.0
    avg_speed_kmh = (s_km / elapsed_hours) if elapsed_hours > 0.0 else 0.0
    if detail_tracking_errors:
        tracking_err = np.asarray(detail_tracking_errors, dtype=float)
        mean_tracking_error_kmh = float(np.mean(tracking_err))
        p95_tracking_error_kmh = float(np.quantile(tracking_err, 0.95))
    else:
        mean_tracking_error_kmh = 0.0
        p95_tracking_error_kmh = 0.0
    final_soc_value = float(out_df['soc'].iloc[-1]) if not out_df.empty else math.nan
    min_soc_value = float(out_df['soc'].min()) if not out_df.empty else math.nan
    if detail_stream.row_count:
        min_soc_value = float(min(min_soc_value, detail_min_soc))
    terminal_usable_energy_wh = (
        max(0.0, final_soc_value - float(model.p.soc_min)) * float(model.p.E_nom_Wh)
        if np.isfinite(final_soc_value) else math.nan
    )
    operational_soc_floor = max(float(model.p.soc_min), float(term_soc_min))
    terminal_dispatchable_energy_wh = (
        max(0.0, final_soc_value - operational_soc_floor) * float(model.p.E_nom_Wh)
        if np.isfinite(final_soc_value) else math.nan
    )
    terminal_soc_target_met = bool(
        soc_finish_target <= 0.0
        or (
            np.isfinite(final_soc_value)
            and final_soc_value >= (term_soc_min - 1.0e-6)
            and final_soc_value <= (soc_finish_target + soc_finish_tol + 1.0e-6)
        )
    )
    warning = ''
    if not log:
        warning = 'no simulation steps were emitted; check forecast_time_mode, start_utc, and forecast coverage.'
    elif not finish_reached:
        warning = 'finish not reached; the run ended before race_km or forecast coverage was exhausted.'
    failed_upper_solves = [row for row in upper_solve_log if not row['success']]
    if failed_upper_solves:
        solver_warning = (
            f"{len(failed_upper_solves)}/{len(upper_solve_log)} upper solves did not report numerical convergence; "
            "inspect upper_solver_diagnostics and pass a non-regression performance gate before adoption."
        )
        warning = f"{warning} {solver_warning}".strip()
    if soc_finish_target > 0.0 and not terminal_soc_target_met:
        terminal_warning = (
            f"terminal SoC {final_soc_value:.6f} is outside the required band "
            f"[{term_soc_min:.6f}, {soc_finish_target + soc_finish_tol:.6f}]."
        )
        warning = f"{warning} {terminal_warning}".strip()
    mission_feasible_all = bool(upper_solve_log) and all(
        bool(row.get('selected_mission_feasible', False)) for row in upper_solve_log
    )
    if upper_solve_log and not mission_feasible_all:
        warning = (
            f"{warning} upper planner selected at least one prediction-infeasible candidate; "
            "do not adopt this run."
        ).strip()
    discrete_global_all_proven = bool(upper_solve_log) and all(
        bool(row.get('discrete_global_proof', False)) for row in upper_solve_log
    )
    continuous_global_all_proven = bool(upper_solve_log) and all(
        bool(row.get('continuous_global_proof', False)) for row in upper_solve_log
    )
    finite_library_global_all_proven = bool(upper_solve_log) and all(
        bool(row.get('finite_library_global_proof', False)) for row in upper_solve_log
    )
    finite_grid_candidates_total = int(sum(int(row.get('discrete_grid_candidates', 0)) for row in upper_solve_log))
    finite_grid_nonfinite_total = int(sum(int(row.get('discrete_grid_nonfinite', 0)) for row in upper_solve_log))
    finite_library_candidates_total = int(sum(int(row.get('finite_library_candidates', 0)) for row in upper_solve_log))
    prediction_execution_soc_tolerance = float(
        cfg.get('mpc', {}).get('prediction_execution_soc_tolerance', 0.005)
    )
    predicted_terminal_soc, latest_predicted_terminal_soc = terminal_soc_predictions(
        upper_solve_log
    )
    prediction_execution_terminal_soc_error = (
        float(final_soc_value - predicted_terminal_soc)
        if np.isfinite(final_soc_value) and np.isfinite(predicted_terminal_soc)
        else math.nan
    )
    prediction_execution_latest_terminal_soc_error = (
        float(final_soc_value - latest_predicted_terminal_soc)
        if np.isfinite(final_soc_value) and np.isfinite(latest_predicted_terminal_soc)
        else math.nan
    )
    prediction_execution_sync_gate_pass = bool(
        np.isfinite(prediction_execution_terminal_soc_error)
        and abs(prediction_execution_terminal_soc_error) <= prediction_execution_soc_tolerance
    )
    if upper_solve_log and not prediction_execution_sync_gate_pass:
        sync_warning = (
            f"prediction/execution terminal SoC mismatch "
            f"{prediction_execution_terminal_soc_error:+.6f} exceeds "
            f"tolerance {prediction_execution_soc_tolerance:.6f}; do not adopt this run."
        )
        warning = f"{warning} {sync_warning}".strip()
    certificate_scope = (
        'exact optimum over every deterministic seed and Cartesian-grid candidate in the declared finite library'
        if finite_library_global_all_proven
        else (
            'every Cartesian speed-grid point was evaluated, but the selected off-grid/local candidate is not a continuous-global proof'
            if discrete_global_all_proven
            else 'no exhaustive finite-grid certificate for every upper solve'
        )
    )
    profile_path_for_validation = getattr(args, 'profile_path_resolved', '')
    model_validation = evaluate_model_validation_gate(cfg, profile_path_for_validation)
    require_model_validation_gate = bool(
        cfg.get('simulation', {}).get('require_model_validation_gate', False)
    )
    if require_model_validation_gate and not bool(model_validation.get('gate_pass', False)):
        model_warning = (
            'vehicle-model independent-validation gate failed; planner results are conditional research outputs '
            'and must not be adopted for production operation.'
        )
        warning = f'{warning} {model_warning}'.strip()
    planner_adoption_gate_pass = bool(
        finish_reached
        and terminal_soc_target_met
        and mission_feasible_all
        and not failed_upper_solves
        and prediction_execution_sync_gate_pass
        and finite_library_global_all_proven
    )
    adoption_gate_pass = bool(
        planner_adoption_gate_pass
        and (not require_model_validation_gate or bool(model_validation.get('gate_pass', False)))
    )
    summary = {
        'profile_name': str(cfg.get('meta', {}).get('name', 'simulation')) if isinstance(cfg, dict) else 'simulation',
        'profile_path': getattr(args, 'profile_path_resolved', ''),
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'start_utc': start_utc.isoformat(),
        'forecast_start_time_utc': forecast_start_time.isoformat(),
        'forecast_mode': forecast_mode,
        'output_tag': getattr(args, 'output_tag', ''),
        'source_revision': source_revision,
        'finish_reached': finish_reached,
        'race_km': float(race_km),
        'final_distance_km': float(min(s_km, race_km)),
        'distance_overshoot_km': float(max(0.0, s_km - race_km)),
        'race_progress_pct': float(min(100.0, max(0.0, 100.0 * s_km / max(race_km, 1.0)))),
        'final_soc': final_soc_value,
        'min_soc': min_soc_value,
        'terminal_soc_min': float(term_soc_min),
        'terminal_soc_target': float(soc_finish_target),
        'terminal_soc_tolerance': float(soc_finish_tol),
        'terminal_soc_target_met': terminal_soc_target_met,
        'operational_soc_floor': operational_soc_floor,
        'terminal_usable_energy_wh': float(terminal_usable_energy_wh),
        'terminal_dispatchable_energy_wh': float(terminal_dispatchable_energy_wh),
        'final_tb_c': float(out_df['Tb_C'].iloc[-1]) if not out_df.empty else math.nan,
        'avg_speed_kmh': float(avg_speed_kmh),
        'elapsed_hours': float(elapsed_hours),
        'execution_model_enabled': bool(exec_model_enabled),
        'execution_inner_dt_sec': float(exec_inner_dt_sec),
        'mean_tracking_error_kmh': float(mean_tracking_error_kmh),
        'p95_tracking_error_kmh': float(p95_tracking_error_kmh),
        'upper_solve_count': int(len(upper_solve_log)),
        'upper_solver_all_success': bool(upper_solve_log) and not failed_upper_solves,
        'upper_solver_failure_count': int(len(failed_upper_solves)),
        'upper_selected_mission_feasible_all': mission_feasible_all,
        'upper_discrete_global_all_proven': discrete_global_all_proven,
        'upper_finite_library_global_all_proven': finite_library_global_all_proven,
        'upper_continuous_global_all_proven': continuous_global_all_proven,
        'upper_finite_grid_candidates_total': finite_grid_candidates_total,
        'upper_finite_grid_nonfinite_total': finite_grid_nonfinite_total,
        'upper_finite_library_candidates_total': finite_library_candidates_total,
        'upper_predicted_terminal_soc': predicted_terminal_soc,
        'upper_initial_predicted_terminal_soc': predicted_terminal_soc,
        'upper_latest_nontrivial_predicted_terminal_soc': latest_predicted_terminal_soc,
        'prediction_execution_terminal_soc_error': prediction_execution_terminal_soc_error,
        'prediction_execution_latest_terminal_soc_error': prediction_execution_latest_terminal_soc_error,
        'prediction_execution_soc_tolerance': prediction_execution_soc_tolerance,
        'prediction_execution_sync_gate_pass': prediction_execution_sync_gate_pass,
        'planner_adoption_gate_pass': planner_adoption_gate_pass,
        'require_model_validation_gate': require_model_validation_gate,
        'model_validation': model_validation,
        'model_validation_gate_pass': bool(model_validation.get('gate_pass', False)),
        'adoption_gate_pass': adoption_gate_pass,
        'upper_global_certificate_scope': certificate_scope,
        'global_optimality_statement': (
            'exact over the fully enumerated finite candidate library; this is not a continuous-domain global proof'
            if finite_library_global_all_proven
            else (
                'Cartesian grid was fully enumerated, but no continuous-domain global proof was produced'
                if discrete_global_all_proven
                else 'no exhaustive finite-grid proof was produced for every upper solve'
            )
        ),
        'upper_solver_diagnostics': upper_solve_log,
        'cpu_sec': float(t_end - t_start),
        'rows': int(len(out_df)),
        'detail_rows': int(detail_stream.row_count),
        'detail_rate_hz': float(detail_rate_hz),
        'detail_streamed': True,
        'soc_guard_intervention_rows': int(soc_guard_intervention_rows),
        'soc_guard_intervention_sec': float(soc_guard_intervention_sec),
        'soc_guard_intervention_occurred': bool(soc_guard_intervention_rows > 0),
        'override_count': int(len(applied_overrides)),
        'overrides': applied_overrides,
        'out_csv': args.out_csv,
        'detail_csv': detail_csv,
        'model_snapshot_id': model_snapshot_id,
        'model_snapshot_yaml': model_snapshot_yaml,
        'plan_csv': plan_csv,
        'report_html': args.report_html,
        'resolved_yaml': args.resolved_yaml,
        'latest_manifest_json': args.latest_manifest_json,
        'warning': warning,
    }
    if args.summary_json:
        ensure_parent_dir(args.summary_json)
        with open(args.summary_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    if args.latest_manifest_json:
        ensure_parent_dir(args.latest_manifest_json)
        with open(args.latest_manifest_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    if args.report_html:
        write_simulation_report(args.report_html, summary, detail_df, flatten_params_for_report(cfg))
    print(f'log saved: {args.out_csv}')
    if log:
        total_time_h = sim_elapsed_sec / 3600.0
        print(f'total_time_h: {total_time_h:.2f}')
        print(f'avg_speed_kmh: {s_km / total_time_h:.2f}')
        print(f'min_soc: {out_df["soc"].min():.3f}')
        print(f'cpu_sec: {t_end - t_start:.2f}')
        if s_km < (race_km - DISTANCE_EPS_KM):
            print('WARN: finish not reached; plan is infeasible under current assumptions.')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        crash_path = ROOT / 'outputs' / 'solar_sim_last_crash.log'
        crash_path.parent.mkdir(parents=True, exist_ok=True)
        report = f"[{datetime.now(timezone.utc).isoformat()}]\n{traceback.format_exc()}\n"
        with crash_path.open('a', encoding='utf-8') as handle:
            handle.write(report)
        print(report, file=sys.stderr, flush=True)
        raise
