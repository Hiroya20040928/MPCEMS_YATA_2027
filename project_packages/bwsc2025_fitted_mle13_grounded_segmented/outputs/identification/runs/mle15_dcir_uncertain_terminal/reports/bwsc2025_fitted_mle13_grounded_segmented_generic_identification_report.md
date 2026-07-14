# bwsc2025_fitted_mle13_grounded_segmented generic identification report

## Inputs

- profile: `profile_mle15_dcir_uncertain_terminal.yaml`
- manifest: `data/identification/identification_manifest.yaml`
- normalized replay log: `data/observed/bwsc2025_observed_log_5s.csv`

## Adopted coefficients

- panel_gain: `1.019917`
- tcell_gain_c_per_wm2: `0.057093`
- soc0: `0.966219`
- E_nom_Wh: `3011.000`
- Q_nom_Ah: `33.000000`
- rint_scale: `0.916355`
- r_line_ohm: `0.009273`
- r_polarization_ohm: `0.081748`
- polarization_tau_sec: `59.971`
- eta_charge: `0.970000`
- CdA: `0.105868`
- Crr: `0.007171`
- P_aux_w: `20.896`
- grade_scale: `0.747521`
- drive_eff_scale: `1.062714`
- headwind_gain: `0.129509`

## Validation

Vehicle coefficients are identified conditionally on measured array power so
forecast/PV error cannot be absorbed into CdA, Crr, or drivetrain efficiency.
The unprefixed metrics below are that conditional vehicle replay.  Keys beginning
with `end_to_end_` use weather plus the PV model and therefore include forecast/PV
error.  Both datasets are retained; neither is substituted for the other.

- power_rmse_clean_w: `277.370`
- voltage_rmse_clean_v: `2.169`
- final_soc_pred: `0.535592`
- retire_anchor_soc_obs: `0.434759`
- retire_anchor_soc_pred: `0.536443`
- retire_anchor_soc_error: `0.101684`
- end_to_end_power_rmse_clean_w: `335.081`
- end_to_end_voltage_rmse_clean_v: `5.564`
- end_to_end_final_soc_pred: `0.266200`

## Terminal anchor

- anchor_s_km: `2831.0`
- anchor_time_utc: `2025-08-29T05:16:00Z`
- anchor_voltage_v: `88.3`
- anchor_current_a: `6.3`
- anchor_temp_c: `11.266667`
- anchor_soc_target: `0.4347590883866299`

## Fit plan

- quality: `ultra`
- battery_restart_count: `8`
- battery_maxiter: `220`
- motion_restart_count: `10`
- motion_maxiter: `260`
- joint_restart_count: `8`
- joint_random_start_count: `28`
- joint_local_topk: `8`
- joint_maxiter: `120`
- fit_stride: `1`
- allow_map_shape_fit: `True`
- post_refine_enabled: `True`

## Stage anchors

- stage_anchor_count: `3`
- stage_anchor_01: `time=2025-08-24T08:42:35Z, s_km=535.0, V=95.7, I=-0.295, SoC=0.6221664419629807, dwell_sec=1470.0`
- stage_anchor_02: `time=2025-08-27T08:43:25Z, s_km=2088.0, V=91.1, I=-1.01, SoC=0.43033476498712253, dwell_sec=970.0`
- stage_anchor_03: `time=2025-08-28T08:18:50Z, s_km=2562.0, V=89.5, I=-0.77, SoC=0.3327302824992214, dwell_sec=1395.0`

## Day metrics

- day 1: dist_end=535.0 km, final_soc=0.5744, power_rmse=428.25 W, voltage_rmse=1.173 V, excluded_power=218, excluded_voltage=0
- day 2: dist_end=1074.0 km, final_soc=0.2671, power_rmse=188.29 W, voltage_rmse=1.523 V, excluded_power=4490, excluded_voltage=35
- day 3: dist_end=1605.0 km, final_soc=0.2751, power_rmse=248.75 W, voltage_rmse=0.701 V, excluded_power=124, excluded_voltage=6
- day 4: dist_end=2088.0 km, final_soc=0.6447, power_rmse=225.50 W, voltage_rmse=2.460 V, excluded_power=626, excluded_voltage=0
- day 5: dist_end=2562.0 km, final_soc=0.4445, power_rmse=216.09 W, voltage_rmse=2.953 V, excluded_power=155, excluded_voltage=0
- day 6: dist_end=2831.0 km, final_soc=0.5356, power_rmse=249.92 W, voltage_rmse=3.443 V, excluded_power=1522, excluded_voltage=192

## Evidence bundle

- actual_event_yaml: `data/identification/evidence/actual_event_annotations.yaml`
- counterfactual_event_yaml: `data/identification/evidence/counterfactual_no_trouble.yaml`
- terminal_anchor_yaml: `data/identification/evidence/terminal_anchor.yaml`
- grounded_map_summary_yaml: `data/identification/evidence/grounded_map_sources.yaml`
- source_inventory_json: `data/identification/evidence/document_inventory.json`
- notes_markdown: `data/identification/evidence/evidence_notes.md`
- explicit_drive_eff_map: `outputs/identification/grounded_base_maps/drive_eff_map.csv`
- explicit_drive_map_eco: `outputs/identification/grounded_base_maps/drive_eff_map_eco.csv`
- explicit_drive_map_power: `outputs/identification/grounded_base_maps/drive_eff_map_power.csv`
- explicit_regen_eff_map: `outputs/identification/grounded_base_maps/regen_eff_map.csv`
- explicit_regen_map_eco: `outputs/identification/grounded_base_maps/regen_eff_map_eco.csv`
- explicit_regen_map_power: `outputs/identification/grounded_base_maps/regen_eff_map_power.csv`
- explicit_rint_map: `outputs/identification/grounded_base_maps/Rint_T_by_soc_grounded.csv`
- explicit_panel_eff_map: `outputs/identification/grounded_base_maps/panel_eff_map.csv`
- explicit_mppt_eff_map: `outputs/identification/grounded_base_maps/mppt_eff_map.csv`
- explicit_ocv_soc_map: `outputs/identification/grounded_base_maps/ocv_soc_curve.csv`
- external_document: `inputs/external_docs/bwsc2025_20260713/analysis_zip`
- external_document: `inputs/external_docs/bwsc2025_20260713/text_zip`
- external_document: `inputs/external_docs/bwsc2025_20260713/pptx/報告会資料_2025_山下将矢.pptx`

## Active maps

- drive_eff_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map.csv`
- drive_map_eco: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map_eco.csv`
- drive_map_power: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map_power.csv`
- regen_eff_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map.csv`
- regen_map_eco: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map_eco.csv`
- regen_map_power: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map_power.csv`
- panel_eff_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/panel_eff_map.csv`
- mppt_eff_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/mppt_eff_map.csv`
- rint_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/Rint_T_by_soc_fitted_grounded.csv`
- ocv_soc_map: `outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/ocv_soc_curve.csv`

## Grounded map provenance

- grounded_map_summary_yaml: `outputs/identification/runs/mle15_dcir_uncertain_terminal/grounded_base_maps/grounded_map_sources.yaml`

## Post refinement

- accepted: `False`
- panel_gain_factor: `1.00000`
- cda_factor: `1.00000`
- crr_factor: `1.00000`
- drive_eff_factor: `1.00000`
- headwind_gain_factor: `1.00000`
- e_nom_factor: `1.00000`
- rint_factor: `1.00000`

## Outputs

- fit summary: `outputs/identification/runs/mle15_dcir_uncertain_terminal/bwsc2025_fitted_mle13_grounded_segmented_generic_fit_summary.yaml`
- current maps and coefficients: `outputs/identification/runs/mle15_dcir_uncertain_terminal/reports/current_maps_and_coefficients.md`
