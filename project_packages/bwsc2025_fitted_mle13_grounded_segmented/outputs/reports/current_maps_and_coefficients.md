# bwsc2025_fitted_mle13_grounded_segmented current maps and coefficients

## Active profile
- `project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_dcir_uncertain_terminal.yaml`

## Active maps
- drive_eff_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map.csv`
- drive_map_eco: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map_eco.csv`
- drive_map_power: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map_power.csv`
- regen_eff_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map.csv`
- regen_map_eco: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map_eco.csv`
- regen_map_power: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map_power.csv`
- rint_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/Rint_T_by_soc_fitted_grounded.csv`
- ocv_soc_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/ocv_soc_curve.csv`
- panel_eff_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/panel_eff_map.csv`
- mppt_eff_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/mppt_eff_map.csv`

## Grounded base map provenance
- summary_yaml: `data/identification/evidence/grounded_map_sources.yaml`

## Adopted scalar coefficients
- operational_simulation_soc0: `0.980000`
- fitted_replay_latent_soc0: `0.966219`
- panel_gain: `1.019917`
- tcell_gain_c_per_wm2: `0.057093`
- E_nom_Wh: `3011.000`
- Q_nom_Ah: `33.000000`
- rint_scale: `0.916355`
- r_line_ohm: `0.009273`
- r_polarization_ohm: `0.081748`
- polarization_tau_sec: `59.970984`
- eta_charge: `0.970000`
- CdA: `0.105868`
- Crr: `0.007171`
- P_aux_w: `20.896`
- P_aux_stopped_w: `20.896`
- P_aux_night_w: `0.000`
- grade_scale: `0.747521`
- drive_eff_scale: `1.062714`
- headwind_gain: `0.129509`

## Final replay metrics
- power_rmse_clean_w: `277.370`
- voltage_rmse_clean_v: `2.169`
- final_soc_pred: `0.535592`
- retire_anchor_soc_obs: `0.434759`
- retire_anchor_soc_pred: `0.536443`
- retire_anchor_soc_error: `0.101684`

## Battery-conditioned replay metrics
- source: observed pack power and current; isolates battery/state reproduction from weather/PV error
- power_rmse_clean_w: `277.370`
- voltage_rmse_clean_v: `0.964`
- final_soc_pred: `0.440615`
- retire_anchor_soc_pred: `0.441292`
- retire_anchor_soc_error: `0.006533`

## End-to-end weather/PV replay metrics
- power_rmse_clean_w: `335.081`
- voltage_rmse_clean_v: `5.564`
- final_soc_pred: `0.266200`
- retire_anchor_soc_pred: `0.267058`

## Terminal SoC evidence gate
- evidence_interval_min: `0.314315`
- evidence_interval_max: `0.460760`
- spread_percentage_points: `14.644`
- high_precision_gate_pass: `False`

## Post refinement
- accepted: `False`
- panel_gain_factor: `1.00000`
- cda_factor: `1.00000`
- crr_factor: `1.00000`
- drive_eff_factor: `1.00000`
- headwind_gain_factor: `1.00000`
- e_nom_factor: `1.00000`
- rint_factor: `1.00000`

## Entry points
- fit summary: `outputs/identification/runs/mle15_dcir_uncertain_terminal/bwsc2025_fitted_mle13_grounded_segmented_generic_fit_summary.yaml`
- report: `outputs/identification/runs/mle15_dcir_uncertain_terminal/reports/bwsc2025_fitted_mle13_grounded_segmented_generic_identification_report.pdf`
