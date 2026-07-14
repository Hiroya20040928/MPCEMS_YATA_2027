# BWSC2025 YATA mle13 grounded segmented package

This is the current evidence-backed BWSC2025 replay and no-trouble planning
example. It uses the 235 kg vehicle mass, the team data bundle, route-aligned
observed weather, explicit trouble annotations, and grounded base maps.

## Profiles

- `profile.yaml`: canonical identified model and live/measurement configuration.
- `profile_fullsim_selflearned.yaml`: 3026.9 km no-trouble nominal planning run.
- `profile_upper_relearned_night_aux_hifi.yaml`: accepted outer-weight search result with the exact validation precision and fidelity settings persisted.

The no-trouble profile uses only official control stops. Historical replay uses
the actual event and stop annotations through the identification manifest. The
two simulations must not be interpreted as the same experiment.

## Initial SoC contract

- `simulation.soc0 = 0.98` is the operational initial charge for the nominal race simulation.
- `identification.fitted_replay_soc0 = 0.8613` is a latent initial state fitted only for historical log replay.
- Running identification does not overwrite the operational initial charge.

## Current model

| Quantity | Value |
|---|---:|
| mass | 235.0 kg |
| CdA | 0.107523 m2 |
| Crr | 0.007638 |
| active auxiliary power | 21.178 W |
| daytime stopped auxiliary power | 21.178 W |
| night auxiliary power | 0 W |
| nominal battery energy | 3187.600 Wh |
| panel gain | 0.921279 |
| drive-efficiency scale | 1.051646 |
| Rint scale | 2.500000 |

Active map paths and provenance are recorded in
`outputs/identification/bwsc2025_fitted_mle13_grounded_segmented_generic_fit_summary.yaml`
and `outputs/reports/current_maps_and_coefficients.md`.

## Identification quality

The current clean validation errors are 324.214 W power RMSE and 7.347 V
voltage RMSE. At 2831 km, the evidence-derived SoC anchor is 0.335559 and the
replay prediction is 0.323541, an error of -0.012018. The terminal anchor is
useful, but the full time-series errors are still too large to call the model a
high-accuracy digital twin. Reports retain this limitation explicitly.

## Commands

```powershell
# Historical replay MLE
python scripts\run_vehicle_identification.py `
  --profile project_packages\bwsc2025_fitted_mle13_grounded_segmented\profile.yaml `
  --quality ultra

# Nominal no-trouble full-course MPC simulation
.\SolarSim.ps1 `
  -Profile project_packages\bwsc2025_fitted_mle13_grounded_segmented\profile_upper_relearned_night_aux_hifi.yaml `
  -Action simulate

# Live WiFi operation
.\SolarSim.ps1 `
  -Profile project_packages\bwsc2025_fitted_mle13_grounded_segmented\profile.yaml `
  -Action live_wifi
```

Every simulation writes a resolved YAML, summary/detail/upper-plan CSV, HTML
report, and latest-run manifest under the profile's configured output directory.

## Accepted no-trouble result

The accepted nominal MPC run completes all 3026.9 km in 148.478 h, passes the
historical 2831 km retirement location at SoC 0.6715, and finishes at SoC
0.3755. It does not replay accidents or trouble stops. The historical replay
and its SoC anchor remain a separate identification experiment.

The 15-dimensional outer search recorded 14 multi-fidelity trials and improved
the independent score from 5330.55 to 6183.74. The inner plan has seven speed
control dimensions. The accepted local refinement reached its 16-iteration
limit, so the result is the best independently validated candidate, not a
global-optimum proof. A converged 64-iteration run and a 2048-candidate run were
both slower and were rejected by the non-regression gate.

Use `outputs/prerace_fullsim_accepted/latest_simulation_run.json` as the stable
result pointer. The Japanese completion report, daily energy CSV, QA data, and
figures are in `outputs/reports/mle13_night_aux_hifi_completion/`.
