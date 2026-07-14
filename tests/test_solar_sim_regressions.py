import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import solar_sim


def test_resolve_forecast_mode_falls_back_without_time_column():
    df = pd.DataFrame({'GHI': [100.0, 200.0]})
    assert solar_sim.resolve_forecast_mode('absolute', df) == 'relative'


def test_forecast_loader_accepts_mixed_fractional_iso_timestamps(tmp_path: Path):
    forecast_csv = tmp_path / 'mixed_time_forecast.csv'
    forecast_csv.write_text(
        'time,GHI,Tamb_C,Tcell_C,headwind_ms\n'
        '2025-08-24T00:00:00+00:00,100,20,22,1\n'
        '2025-08-24T00:10:00.125000+00:00,200,21,24,2\n',
        encoding='utf-8',
    )

    loaded = solar_sim.load_forecast_dataframe(str(forecast_csv), 'UTC')

    assert len(loaded) == 2
    assert loaded['time'].notna().all()
    assert str(loaded['time'].dt.tz) == 'UTC'


def test_failed_optimizer_result_falls_back_to_initial_guess():
    class DummyResult:
        success = False
        status = 1
        message = 'iteration limit reached'
        x = np.array([3.0, 4.0], dtype=float)

    selected = solar_sim.select_optimized_vector(DummyResult(), np.array([1.0, 2.0], dtype=float), label='unit')
    np.testing.assert_allclose(selected, np.array([1.0, 2.0], dtype=float))


def test_successful_optimizer_result_is_used():
    class DummyResult:
        success = True
        status = 0
        message = 'ok'
        x = np.array([3.0, 4.0], dtype=float)

    selected = solar_sim.select_optimized_vector(DummyResult(), np.array([1.0, 2.0], dtype=float), label='unit')
    np.testing.assert_allclose(selected, np.array([3.0, 4.0], dtype=float))


def test_step_duration_is_clipped_at_race_finish():
    clipped = solar_sim.limit_step_duration_to_distance(600.0, 72.0, 0.95, 1.0)
    assert clipped == pytest.approx(2.5, abs=1.0e-9)


def test_workspace_revision_payload_is_json_serializable():
    payload = solar_sim.get_workspace_revision(solar_sim.ROOT)
    assert isinstance(payload, dict)
    json.dumps(payload, ensure_ascii=False)


def test_cli_summary_never_overshoots_race_distance(tmp_path: Path):
    repo_root = solar_sim.ROOT
    forecast_csv = tmp_path / 'forecast.csv'
    route_csv = tmp_path / 'route.csv'
    stop_yaml = tmp_path / 'stops.yaml'
    params_yaml = tmp_path / 'params.yaml'
    out_csv = tmp_path / 'sim.csv'
    detail_csv = tmp_path / 'sim_detail.csv'
    summary_json = tmp_path / 'summary.json'

    forecast_csv.write_text('GHI,Tamb_C,Tcell_C,headwind_ms\n850,30,42,0\n850,30,42,0\n', encoding='utf-8')
    route_csv.write_text('dist_km,slope_pct,headwind_ms,v_max_kmh\n0.0,0.0,0.0,110.0\n1.0,0.0,0.0,110.0\n', encoding='utf-8')
    stop_yaml.write_text('stops: []\n', encoding='utf-8')
    params_yaml.write_text(
        yaml.safe_dump(
            {
                'model': {
                    'm': 235.0,
                    'CdA': 0.11,
                    'Crr': 0.01,
                    'P_aux': 21.0,
                    'E_nom_Wh': 3026.0,
                    'V_min': 77.0,
                    'V_max': 103.0,
                    'I_max': 40.0,
                    'I_chg_min': -16.5,
                    'soc_min': 0.1,
                    'soc_max': 0.98,
                    'pv_area': 6.0,
                    'pv_eta_ref': 0.24,
                    'mppt_eta': 0.95,
                },
                'mpc': {
                    'race_km': 1.0,
                    'v_max_kmh': 110.0,
                    'upper_mode': 'time',
                    'terminal_soc_min': 0.1,
                },
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding='utf-8',
    )

    cmd = [
        sys.executable,
        str(repo_root / 'scripts' / 'solar_sim.py'),
        '--params_yaml',
        str(params_yaml),
        '--forecast_csv',
        str(forecast_csv),
        '--route_profile_csv',
        str(route_csv),
        '--stop_yaml',
        str(stop_yaml),
        '--drive_eff_map',
        str(repo_root / 'maps' / 'drive_eff_map.csv'),
        '--regen_eff_map',
        str(repo_root / 'maps' / 'regen_eff_map.csv'),
        '--rint_map',
        str(repo_root / 'maps' / 'Rint_T_by_soc.csv'),
        '--panel_eff_map',
        str(repo_root / 'maps' / 'panel_eff_map.csv'),
        '--mppt_eff_map',
        str(repo_root / 'maps' / 'mppt_eff_map.csv'),
        '--out_csv',
        str(out_csv),
        '--out_detail_csv',
        str(detail_csv),
        '--summary_json',
        str(summary_json),
        '--race_km',
        '1.0',
        '--dt',
        '600',
        '--horizon_steps',
        '1',
        '--v0_kmh',
        '90',
        '--soc0',
        '0.95',
        '--Tb0',
        '30',
    ]
    subprocess.run(cmd, cwd=repo_root, check=True)

    summary = json.loads(summary_json.read_text(encoding='utf-8'))
    assert summary['finish_reached'] is True
    assert summary['final_distance_km'] == pytest.approx(1.0, abs=1.0e-9)
    assert summary['distance_overshoot_km'] == pytest.approx(0.0, abs=1.0e-9)
    detail = pd.read_csv(detail_csv)
    required = {
        'soc', 'soc_end', 'usable_battery_start_Wh', 'usable_battery_end_Wh',
        'eta_panel', 'eta_mppt', 'P_pv_raw', 'P_pv', 'P_pack',
        'torque_drive_nm', 'omega_motor_radps', 'Rtotal', 'iv_discriminant',
        'E_pv_step_Wh', 'E_pv_cumulative_Wh', 'param_m', 'param_CdA',
        'param_E_nom_Wh', 'map_drive_eff_map',
    }
    assert required.issubset(detail.columns)
    assert detail['time_local'].notna().all()
    assert detail.loc[0, 'param_m'] == pytest.approx(235.0)
    assert detail.loc[0, 'P_pack'] == pytest.approx(
        detail.loc[0, 'P_battery_terminal'] + detail.loc[0, 'power_balance_residual_W'],
        abs=1.0e-6,
    )


def test_profile_override_changes_runtime_race_distance(tmp_path: Path):
    repo_root = solar_sim.ROOT
    forecast_csv = tmp_path / 'forecast.csv'
    route_csv = tmp_path / 'route.csv'
    stop_yaml = tmp_path / 'stops.yaml'
    profile_yaml = tmp_path / 'profile.yaml'
    out_csv = tmp_path / 'sim.csv'
    summary_json = tmp_path / 'summary.json'

    forecast_csv.write_text('GHI,Tamb_C,Tcell_C,headwind_ms\n850,30,42,0\n850,30,42,0\n', encoding='utf-8')
    route_csv.write_text('dist_km,slope_pct,headwind_ms,v_max_kmh\n0.0,0.0,0.0,110.0\n1.0,0.0,0.0,110.0\n', encoding='utf-8')
    stop_yaml.write_text('stops: []\n', encoding='utf-8')
    profile_yaml.write_text(
        yaml.safe_dump(
            {
                'paths': {
                    'forecast_csv': str(forecast_csv),
                    'route_profile_csv': str(route_csv),
                    'stop_yaml': str(stop_yaml),
                    'drive_eff_map': str(repo_root / 'maps' / 'drive_eff_map.csv'),
                    'regen_eff_map': str(repo_root / 'maps' / 'regen_eff_map.csv'),
                    'rint_map': str(repo_root / 'maps' / 'Rint_T_by_soc.csv'),
                    'panel_eff_map': str(repo_root / 'maps' / 'panel_eff_map.csv'),
                    'mppt_eff_map': str(repo_root / 'maps' / 'mppt_eff_map.csv'),
                },
                'model': {
                    'm': 235.0,
                    'CdA': 0.11,
                    'Crr': 0.01,
                    'P_aux': 21.0,
                    'E_nom_Wh': 3026.0,
                    'V_min': 77.0,
                    'V_max': 103.0,
                    'I_max': 40.0,
                    'I_chg_min': -16.5,
                    'soc_min': 0.1,
                    'soc_max': 0.98,
                    'pv_area': 6.0,
                    'pv_eta_ref': 0.24,
                    'mppt_eta': 0.95,
                },
                'mpc': {
                    'race_km': 1.0,
                    'v_max_kmh': 110.0,
                    'upper_mode': 'time',
                    'terminal_soc_min': 0.1,
                },
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding='utf-8',
    )

    cmd = [
        sys.executable,
        str(repo_root / 'scripts' / 'solar_sim.py'),
        '--profile_yaml',
        str(profile_yaml),
        '--out_csv',
        str(out_csv),
        '--summary_json',
        str(summary_json),
        '--override',
        'mpc.race_km=0.5',
        '--override',
        'mpc.upper_horizon_km=0.5',
        '--override',
        'mpc.upper_max_steps=1',
        '--override',
        'simulation.auto_version_outputs=false',
        '--dt',
        '600',
        '--horizon_steps',
        '1',
        '--v0_kmh',
        '90',
        '--soc0',
        '0.95',
        '--Tb0',
        '30',
    ]
    subprocess.run(cmd, cwd=repo_root, check=True)

    summary = json.loads(summary_json.read_text(encoding='utf-8'))
    assert summary['finish_reached'] is True
    assert summary['final_distance_km'] == pytest.approx(0.5, abs=1.0e-9)
    assert summary['distance_overshoot_km'] == pytest.approx(0.0, abs=1.0e-9)
