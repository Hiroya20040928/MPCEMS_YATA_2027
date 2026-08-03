#!/usr/bin/env python3
"""Compatibility guard for the retired pointwise (OCV-V)/I shortcut."""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pulse_csv', required=True)
    ap.add_argument('--ocv_csv', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.parse_args()
    raise SystemExit(
        'build_rint_map_from_timeseries.py is retired: (OCV-V)/I mixes instantaneous '
        'resistance, wiring, polarization, OCV error, and sensor timing. Run '
        'scripts/fit_battery_ecm_from_pulses.py instead.'
    )


if __name__ == '__main__':
    main()
