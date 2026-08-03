#!/usr/bin/env python3
"""Compatibility guard for the retired low-current OCV shortcut."""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rest_csv', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.parse_args()
    raise SystemExit(
        'build_ocv_curve.py is retired: low current is not proof of equilibrium OCV. '
        'Run scripts/fit_battery_ecm_from_pulses.py with independent SoC, long-rest, '
        'sub-second pulse data, and a held-out split.'
    )


if __name__ == '__main__':
    main()
