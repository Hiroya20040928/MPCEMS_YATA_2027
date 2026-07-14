# profile_mle15_fastest_certified 同定・全行程シミュレーション統合報告書

## 使用成果物
- profile: `profile_mle15_fastest_certified.yaml`
- fit summary: `outputs/identification/runs/mle15_dcir_uncertain_terminal/bwsc2025_fitted_mle13_grounded_segmented_generic_fit_summary.yaml`
- replay validation: `outputs/identification/runs/mle15_dcir_uncertain_terminal/replay_validation_battery_conditioned.csv`
- terminal consistency: `outputs/identification/runs/mle15_dcir_uncertain_terminal/terminal_soc_consistency.yaml`
- fullsim manifest: `outputs/profile_mle15_fastest_certified/latest_simulation_run.json`

## 採用係数
- operational_soc0: `0.980000`
- fitted_latent_soc0: `0.966219`
- vehicle_mass_kg: `235.000`
- panel_gain: `1.019917`
- tcell_gain_c_per_wm2: `0.057093`
- soc0: `0.966219`
- E_nom_Wh: `3011.000`
- Q_nom_Ah: `33.000000`
- rint_scale: `0.916355`
- r_line_ohm: `0.009273`
- r_polarization_ohm: `0.081748`
- polarization_tau_sec: `59.970984`
- CdA: `0.105868`
- Crr: `0.007171`
- P_aux_w: `20.896`
- drive_eff_scale: `1.062714`
- headwind_gain: `0.129509`

### 物理制約・境界診断
- E_nom_Wh bounds: `[2400.0, 3011.0]`
- rint_scale bounds: `[0.900, 0.960]`
- eta_charge bounds: `[0.970, 0.999]`
- physical_parameter_gate_pass: `True`
- boundary_flags: `{'e_nom_at_min': False, 'e_nom_at_max': True, 'rint_scale_at_min': False, 'rint_scale_at_max': False, 'eta_charge_at_min': True, 'eta_charge_at_max': False}`
- residual_precision_gate_pass: `False`
- high_precision_claim_allowed: `False`

## 同定モデルと数式

車輪機械出力とpack電力は次で評価する。

`P_mech = (0.5*rho*CdA*(v+w_head)^2 + m*g*Crr*cos(theta) + m*g*sin(theta))*v`

`P_pack = P_mech/(eta_drive*eta_inv) + P_aux - P_pv`

`P_pv = eta_panel(G,T_cell)*eta_mppt(G,T_cell)*A_pv*G`

電池端子は `V = OCV(z) - I*(k_R*R_map(T,z)+R_line) - V_p`、
分極枝は `dV_p/dt = (R_p*I - V_p)/tau_p`、状態は
`z[k+1] = z[k] - eta(I)*I*dt/(3600*Q_nom)` とする。
係数とmap補正は、物理boundと製品・試験由来base mapを保持しながら、
`theta_hat = argmin sum rho_Huber(y-y_hat(theta))/sigma^2 + prior(theta)`
で推定する。車体係数の検証には実測PVを条件として用い、天候・PVモデルの
誤差をCdA、Crr、駆動効率へ吸収させない。

2831 km終端SoCは独立に、(1) `z_V = OCV^-1(V+I*R)`、
(2) `z_E = 1335/3011`、(3) `z_Q = z_start - integral(eta(I) I dt)/(3600 Q_nom)`
から算出する。三値が受入幅内で一致しない限り、終端一点の一致を高精度判定に使わない。

## 実走行再現検証
- 検証規約: 接頭辞なしの指標は実測PVで車体係数を検証し、`end_to_end_*` は天候・PVモデル誤差も含む
- power_rmse_clean_w: `277.370`
- voltage_rmse_clean_v: `2.169`
- final_soc_pred: `0.535592`
- retire_anchor_soc_obs: `0.434759`
- retire_anchor_soc_pred: `0.536443`
- retire_anchor_soc_error: `0.101684`
- end_to_end_power_rmse_clean_w: `335.081`
- end_to_end_voltage_rmse_clean_v: `5.564`

## モデル受入判定
- conditional power RMSE day-block bootstrap 95% CI: `[216.438, 356.613] W`
- conditional power NRMSE / observed power RMS: `0.602730`
- conditional voltage RMSE day-block bootstrap 95% CI: `[0.643, 1.283] V`
- bootstrap day blocks / draws: `6 / 10000`
- high_precision_gate_pass: `False`
- terminal_soc_evidence_interval: `[0.314315, 0.460760]`
- terminal_soc_evidence_spread_percentage_points: `14.644`
- random_effects_soc: `0.404358`
- random_effects_ci95: `[0.314169, 0.494547]`
- heterogeneity_I2_pct: `0.000`
- fusion_caution: The random-effects center summarizes conflicting channels; it does not override the evidence-spread high-precision gate.
- interpretation: Independent evidence conflicts; do not claim a high-precision terminal SoC or force one channel as exact truth.

条件付きreplayは実測PVを用いて車体側係数を分離検証する。end-to-end replayは
天候・PV予測誤差も含む。独立した終端SoC根拠が相互に矛盾している場合、
end-to-end終端誤差が小さいことだけではモデル高精度の証明にならない。

## 2831 km終端アンカー
- s_km: `2831.0`
- time_utc: `2025-08-29T05:16:00Z`
- voltage_v: `88.3`
- current_a: `6.3`
- temp_c: `11.266667`
- soc_target: `0.4347590883866299`

## 人間実走行とトラブルなしMPCの比較

チーム資料の「コースアウトだけを除く」単純外挿は、2831 km時点の残量
`1335.0 Wh` と
その後の発電 `450.0 Wh` から
`2961.0 km` を見込む。一方、本fullsimは
Day 2のパネル損失、Day 4/5の充電遅延、Day 6の70分停止、最後のコースアウトを
すべて除いた反実仮想であり、3026.9 kmまでMPCが速度を最適化する。両者は同じ条件ではない。

- historical replay reconstructed SoC at 2831 km: `0.440615`
- independent evidence random-effects SoC at 2831 km: `0.404358`
- no-trouble MPC SoC at 2831 km: `0.432303`
- MPC minus fused-human usable-energy equivalent: `84.142 Wh`
- first 3 km/h moving-speed divergence checkpoint: `2000.0 km`

`human_reconstructed_soc` は独立BMS測定値ではなく、実速度・実電力・実停止列へ同定モデルを適用した再構成値である。
さらに日／セグメント開始時に観測アンカーへ再初期化されるため、長距離の連続coulomb countとはみなさない。
終端のエネルギー差はこの列ではなく、独立3チャネルのrandom-effects融合値を基準に算出する。

| segment | v_human_kmh | v_mpc_kmh | z_human_segment | z_mpc | z_gap |
| --- | --- | --- | --- | --- | --- |
| 0-500.0 | 68.4150 | 70.0000 | 0.5997 | 0.8344 | 0.2347 |
| 500-1000.0 | 69.1308 | 70.0000 | 0.3946 | 0.8773 | 0.4827 |
| 1000-1500.0 | 68.3143 | 70.0000 | 0.6043 | 0.9800 | 0.3757 |
| 1500-2000.0 | 65.8886 | 70.0000 | 0.2307 | 0.5174 | 0.2868 |
| 2000-2500.0 | 66.5009 | 69.4456 | 0.3790 | 0.5814 | 0.2024 |
| 2500-2831.0 | 63.9624 | 67.9445 | 0.4406 | 0.4323 | -0.0083 |

### 日別到達距離
| local_date | human_end_s_km | mpc_end_s_km | mpc_progress_lead_km |
| --- | --- | --- | --- |
| 2025-08-24 | 535.0000 | 568.8472 | 33.8472 |
| 2025-08-25 | 1074.0000 | 1128.8472 | 54.8472 |
| 2025-08-26 | 1605.0000 | 1688.8472 | 83.8472 |
| 2025-08-27 | 2088.0000 | 2248.1843 | 160.1843 |
| 2025-08-28 | 2562.0000 | 2796.1094 | 234.1094 |
| 2025-08-29 | 2831.0000 | 3026.9000 | 195.9000 |

![実走行再構成とMPCの距離別比較](profile_mle15_fastest_certified_fit_fullsim_report_human_mpc_distance.jpg)

## 使用中マップ
| map | path |
| --- | --- |
| drive_eff_map | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map.csv |
| drive_map_eco | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map_eco.csv |
| drive_map_power | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/drive_eff_map_power.csv |
| mppt_eff_map | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/mppt_eff_map.csv |
| ocv_soc_map | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/ocv_soc_curve.csv |
| panel_eff_map | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/panel_eff_map.csv |
| regen_eff_map | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map.csv |
| regen_map_eco | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map_eco.csv |
| regen_map_power | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/regen_eff_map_power.csv |
| rint_map | outputs/identification/runs/mle15_dcir_uncertain_terminal/adopted_maps/Rint_T_by_soc_fitted_grounded.csv |

### Base mapの製品・試験根拠
- grounded provenance YAML: `data/identification/evidence/grounded_map_sources.yaml`

| component | source_files | method | reference_values |
| --- | --- | --- | --- |
| battery_ocv | 放電実験データからのSOC_V対応表.xlsx | Loaded 0.2C-equivalent discharge table corrected to pseudo-OCV by adding back the DC/pulse cell-resistance prior; the 1 kHz AC impedance is retained only as product provenance. | loaded_test_current_a=10.0; loaded_test_parallel_count=9.0; pack_series_count=25.0; pack_parallel_count=6.0; cell_ac_impedance_ohm_ref=0.01; cell_dc_resistance_ohm_ref=0.04; dc_resistance_normalization_soc=0.5; soc_shape_exponent=0.6 |
| battery_rint | 放電実験データからのSOC_V対応表.xlsx; 2023-野村商会-Nomura-Co-7043125SH1-SP1-RD-77G-Ver0.pdf | SOC dependence from loaded-voltage-curve slope, normalized to the 40 mOhm/cell DC/pulse engineering prior and temperature-scaled by datasheet capacity-vs-temperature anchors; the 10 mOhm/cell product value is 1 kHz AC impedance and is not used as DC resistance. | cell_ac_impedance_ohm_product_spec=0.01; cell_dc_resistance_ohm_engineering_prior=0.04; dc_resistance_normalization_soc=0.5; mid_soc_pack_dc_resistance_ohm=0.16666666666666666 |
| drive_regen | WSC_20230915_和歌山大学様_M2096_特性データ.xlsx | Measured total efficiency rows eta_t(%) were scattered-interpolated over the reference v-tau grid; regen was derived from drive efficiency with charge-side loss. | eco_sample_count=29; power_sample_count=30 |
| panel | 2024-NOM-E66Me3-125X125-Sunpower-JPNOM-ST-仕様書.pdf; ソーラーパネル仕様書(Sun Power).pdf | Bare-cell STC efficiency and temperature coefficient from the panel documents, with a mild low-irradiance factor. | eta_ref=0.242; temp_coeff_per_c=-0.0032 |
| mppt | 昇圧型ＭＰＰＴ　ＰＴ２０９Ｕ.PDF; ソーラーパネル仕様書(Sun Power).pdf | Base MPPT efficiency from the documented 3% conversion loss, with 2 W self-consumption and a small low-power/high-temperature penalty. | base_eff=0.97; self_power_w=2.0 |

### MLE形状補正
- adoption status: `accepted`
- baseline score: `338.60782115704774`
- adopted score: `336.37662398812324`

| map | samples | reason | rmse_before | rmse_after | corr_min | corr_max |
| --- | --- | --- | --- | --- | --- | --- |
| drive_eff_map | 644 | fitted | 0.13370584424172882 | 0.10411673144145624 | 0.9057523190336269 | 1.001516173205657 |
| mppt_eff_map | 3042 | shared_from_panel_mppt_combined | 159.77096041312834 | 158.1358659453784 | 0.9923971538561266 | 1.0411187444397383 |
| ocv_soc_map | 15063 | fitted |  |  |  |  |
| panel_eff_map | 3042 | shared_from_panel_mppt_combined | 159.77096041312834 | 158.1358659453784 | 0.9923971538561266 | 1.0411187444397383 |
| panel_mppt_combined | 3042 | fitted | 159.77096041312834 | 158.1358659453784 | 0.9923971538561266 | 1.0411187444397383 |
| regen_eff_map | 0 | insufficient_samples | nan | nan | 1.0 | 1.0 |
| rint_map | 23986 | fitted | 0.1563318950792541 | 0.1481827989779451 | 0.9482432923222067 | 1.012091767142691 |

## 日別replay残差
| local_date | rows | max_s_km | power_rmse_w | power_mae_w | voltage_rmse_v | voltage_mae_v |
| --- | --- | --- | --- | --- | --- | --- |
| 2025-08-24 | 6942 | 535.0000 | 428.2518 | 267.8404 | 0.9351 | 0.8838 |
| 2025-08-25 | 3627 | 1074.0000 | 188.2917 | 113.8496 | 0.4016 | 0.3497 |
| 2025-08-26 | 7744 | 1605.0000 | 248.7522 | 142.3443 | 0.8122 | 0.6853 |
| 2025-08-27 | 7464 | 2088.0000 | 225.5019 | 144.8188 | 0.9815 | 0.9096 |
| 2025-08-28 | 7487 | 2562.0000 | 216.0916 | 144.0422 | 0.4415 | 0.3956 |
| 2025-08-29 | 3521 | 2720.0000 | 249.9243 | 145.5734 | 1.8388 | 1.6515 |

## 電力残差最大点
| time_utc | s_km | speed_kmh | power_resid_w | battery_power_w_obs | battery_power_w_pred |
| --- | --- | --- | --- | --- | --- |
| 2025-08-28T23:16:05Z | 2562.6808 | 80 | -2934.8163 | -1049.3000 | 1885.5163 |
| 2025-08-24T01:15:35Z | 147.5951 | 79 | -2719.2253 | -166.9000 | 2552.3253 |
| 2025-08-24T01:37:00Z | 172.4924 | 52 | 2636.0893 | 1994.2000 | -641.8893 |
| 2025-08-26T07:05:40Z | 1579.4880 | 75 | -2605.8529 | -879.9000 | 1725.9529 |
| 2025-08-26T07:05:35Z | 1579.3818 | 74 | -2551.6190 | -633.7000 | 1917.9190 |
| 2025-08-24T01:35:15Z | 170.7115 | 65 | 2546.2579 | 453.0000 | -2093.2579 |
| 2025-08-24T03:13:00Z | 257.5953 | 60 | 2470.6649 | 406.4000 | -2064.2649 |
| 2025-08-27T05:28:20Z | 2022.6157 | 49 | 2443.6986 | 1554.2000 | -889.4986 |

## 電圧残差最大点
| time_utc | s_km | speed_kmh | voltage_resid_v | battery_voltage_v_obs | battery_voltage_v_pred |
| --- | --- | --- | --- | --- | --- |
| 2025-08-25T21:19:50Z | 1074.0000 | 3 | -10.0383 | 79.7000 | 89.7383 |
| 2025-08-28T23:34:00Z | 2583.4633 | 71 | -6.3800 | 89.6000 | 95.9800 |
| 2025-08-28T23:34:25Z | 2584.0000 | 0 | -4.1068 | 92.0000 | 96.1068 |
| 2025-08-29T03:04:35Z | 2720.0000 | 0 | -2.8173 | 93.7000 | 96.5173 |
| 2025-08-29T03:03:35Z | 2720.0000 | 0 | -2.8127 | 93.6000 | 96.4127 |
| 2025-08-29T03:05:40Z | 2720.0000 | 0 | -2.7977 | 93.9000 | 96.6977 |
| 2025-08-29T03:04:25Z | 2720.0000 | 0 | -2.7968 | 93.7000 | 96.4968 |
| 2025-08-29T03:03:25Z | 2720.0000 | 0 | -2.7964 | 93.6000 | 96.3964 |

## 予測器・実行器同期
- 充放電状態式は両者とも `model.soc_step()` を使用し、充電効率を同一に適用する。
- 時変向かい風は weather grid を正とし、route 値は欠損時だけ fallback とする。
- 制御停止、走行時間窓、翌朝開始、適応ホライズン距離境界で両者を同じ時刻・地点に分割する。
- 満充電超過は PV curtailment として SoC 上限へ固定し、未完走・下限違反・終端帯違反を辞書式に実行可能解より劣後させる。
- `adoption_gate_pass` は完走、終端帯、予測制約、solver、有限ライブラリ全列挙、予測実行同期を同時に要求する。

## 全行程シミュレーション結果
- finish_reached: `True`
- final_distance_km: `3026.9`
- race_progress_pct: `100.0`
- final_soc: `0.10709817012490229`
- min_soc: `0.10709817012490229`
- avg_speed_kmh: `24.589884295362214`
- elapsed_hours: `123.09533317205928`
- terminal_soc_target_met: `True`
- terminal_usable_energy_wh: `21.372590246080776`
- upper_solver_all_success: `True`
- finite_grid_all_proven: `True`
- finite_library_all_proven: `True`
- finite_grid_candidates_evaluated: `10000`
- finite_library_candidates_evaluated: `10012`
- finite_grid_nonfinite_evaluations: `0`
- selected_speed_controls_kmh: `[[70.0, 70.0, 70.0, 67.0]]`
- predicted_terminal_soc: `0.10869018917459357`
- prediction_execution_terminal_soc_error: `-0.001592019049691279`
- prediction_execution_sync_gate_pass: `True`
- adoption_gate_pass: `True`
- certificate_scope: `exact optimum over every deterministic seed and Cartesian-grid candidate in the declared finite library`
- cpu_sec: `418.96388721303083`
- out_csv: `../profile_mle15_fastest_certified/profile_mle15_fastest_certified_fullcourse_20260714_205250_06f3e495.csv`
- plan_csv: `../profile_mle15_fastest_certified/profile_mle15_fastest_certified_fullcourse_upper_plan_20260714_205250_06f3e495.csv`

## 日別全行程シミュレーション
| local_date | rows | end_s_km | min_soc | end_soc | avg_v_exec_kmh | avg_v_cmd_kmh |
| --- | --- | --- | --- | --- | --- | --- |
| 2025-08-24 | 101 | 568.8472 | 0.4921 | 0.8844 | 38.1188 | 38.1188 |
| 2025-08-25 | 148 | 1128.8472 | 0.6330 | 0.9088 | 24.5946 | 24.5946 |
| 2025-08-26 | 146 | 1688.8472 | 0.6613 | 0.7586 | 23.9726 | 23.9726 |
| 2025-08-27 | 146 | 2248.1843 | 0.4720 | 0.6559 | 23.9447 | 23.9447 |
| 2025-08-28 | 147 | 2796.1094 | 0.3798 | 0.5761 | 23.7677 | 23.7677 |
| 2025-08-29 | 69 | 3026.9000 | 0.1071 | 0.1071 | 20.3853 | 20.3853 |

## 根拠文献
- Rawlings, Mayne, Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., 2020.
- Huber, "Robust Estimation of a Location Parameter," *Annals of Mathematical Statistics*, 1964, doi:10.1214/aoms/1177703732.
- Byrd, Lu, Nocedal, Zhu, "A Limited Memory Algorithm for Bound Constrained Optimization," *SIAM J. Sci. Comput.*, 1995, doi:10.1137/0916069.
- de Boer et al., "A Tutorial on the Cross-Entropy Method," *Annals of Operations Research*, 2005, doi:10.1007/s10479-005-5724-z.
- DerSimonian and Laird, "Meta-analysis in clinical trials," *Controlled Clinical Trials*, 1986, doi:10.1016/0197-2456(86)90046-2.
- Ljung, *System Identification: Theory for the User*, 2nd ed., 1999.
- Plett, *Battery Management Systems, Vol. I: Battery Modeling*, 2015.
- Endres, Sandrock, Focke, "A simplicial homology algorithm for Lipschitz optimisation," *Journal of Global Optimization*, 2018, doi:10.1007/s10898-018-0645-y.
