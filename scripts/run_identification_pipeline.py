#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mpc_solarcar.solar_profile import get_section, load_profile


def run(cmd):
    print('RUN', ' '.join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile_yaml', required=True)
    ap.add_argument('--input_dir', default='')
    ap.add_argument('--output_dir', default='')
    args = ap.parse_args()

    profile_path, cfg = load_profile(args.profile_yaml)
    ident_cfg = get_section(cfg, 'identification')
    model_cfg = get_section(cfg, 'model')
    input_dir = os.path.abspath(args.input_dir or ident_cfg.get('input_dir', 'data/identification/raw'))
    output_dir = os.path.abspath(args.output_dir or ident_cfg.get('output_dir', 'outputs/identification'))
    os.makedirs(output_dir, exist_ok=True)

    python = sys.executable

    gps_csv = os.path.join(input_dir, 'gps_track.csv')
    if os.path.exists(gps_csv):
        run([
            python, 'scripts/build_route_profile_from_gps.py',
            '--gps_csv', gps_csv,
            '--out_waypoints_csv', os.path.join(output_dir, 'route_waypoints_identified.csv'),
            '--out_profile_csv', os.path.join(output_dir, 'route_profile_identified.csv'),
        ])

    rest_csv = os.path.join(input_dir, 'battery_rest.csv')
    pulse_csv = os.path.join(input_dir, 'battery_pulse.csv')
    if os.path.exists(rest_csv) != os.path.exists(pulse_csv):
        raise ValueError(
            'battery identification requires both battery_rest.csv and battery_pulse.csv; '
            'a loaded voltage curve alone cannot separate OCV, R0, and polarization'
        )
    if os.path.exists(rest_csv) and os.path.exists(pulse_csv):
        run([
            python, 'scripts/fit_battery_ecm_from_pulses.py',
            '--rest-csv', rest_csv,
            '--pulse-csv', pulse_csv,
            '--output-dir', os.path.join(output_dir, 'battery_ecm'),
            '--operational-soc-min', str(model_cfg.get('soc_min', 0.05)),
            '--operational-soc-max', str(model_cfg.get('soc_max', 0.95)),
        ])

    panel_csv = os.path.join(input_dir, 'panel_sweep.csv')
    if os.path.exists(panel_csv):
        run([
            python, 'scripts/build_pv_maps_from_csv.py',
            '--panel_csv', panel_csv,
            '--out_panel_csv', os.path.join(output_dir, 'panel_eff_map_identified.csv'),
            '--out_mppt_csv', os.path.join(output_dir, 'mppt_eff_map_identified.csv'),
        ])

    drive_csv = os.path.join(input_dir, 'drive_timeseries.csv')
    if os.path.exists(drive_csv):
        run([
            python, 'scripts/fit_vehicle_params.py',
            '--drive_csv', drive_csv,
            '--out_yaml', os.path.join(output_dir, 'vehicle_model_fit.yaml'),
            '--mass_kg', str(model_cfg.get('m', 224.0)),
            '--rho', str(model_cfg.get('rho', 1.18)),
            '--pv_area_m2', str(model_cfg.get('pv_area', 6.0)),
            '--pv_eta_ref', str(model_cfg.get('pv_eta_ref', 0.24)),
            '--mppt_eta', str(model_cfg.get('mppt_eta', 0.95)),
        ])

    print(f'identification outputs saved under: {output_dir}')


if __name__ == '__main__':
    main()
