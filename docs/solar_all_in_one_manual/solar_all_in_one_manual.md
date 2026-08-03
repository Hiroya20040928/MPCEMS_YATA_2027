# 改良版ソーラーカーパッケージ オールインワン解説

## 目的
- `SolarSim.ps1` から何が起動するか
- `sim / measure / live / live_wifi / forecast / identify` がどう繋がるか
- 実測ログからの MLE / replay fitting がどの値を更新し、`profile.yaml` と maps にどう反映されるか
- WiFi 文字列テレメトリをどう送受信するか
- 現在の maps / coefficients の所在

## 重要な source 入口
- `SolarSim.ps1`
- `scripts/solar_control.sh`
- `launch/solarcar_sim.launch.py`
- `launch/solar_measurement.launch.py`
- `launch/solar_race_live.launch.py`
- `launch/solar_race_live_wifi.launch.py`
- `scripts/solar_sim.py`
- `scripts/fetch_weather_forecast.py`
- `scripts/run_identification_pipeline.py`
- `scripts/run_vehicle_identification.py`
- `mpc_solarcar/mpc_node.py`
- `mpc_solarcar/solar_state_node.py`
- `mpc_solarcar/telemetry_text_bridge_node.py`
- `mpc_solarcar/wind_correction_node.py`
- `mpc_solarcar/speed_command_bridge_node.py`
- `mpc_solarcar/weather_fetch_node.py`
- `mpc_solarcar/solar_autocal_node.py`
- `mpc_solarcar/solar_profile.py`
- `mpc_solarcar/weather_utils.py`

## mode ごとの骨格
- `sim`: `gps_sim_node + solar_state_node + mpc_node + dashboard_node`
- `measure`: `distance_node + grade_node + solar_logger_node + dashboard_node`
- `live`: `weather_fetch_node + mpc_node + solar_autocal_node + speed_command_bridge_node + solar_logger_node + dashboard_node`
- `live_wifi`: `telemetry_text_bridge_node + wind_correction_node + live 構成一式`
- `forecast`: `scripts/fetch_weather_forecast.py`
- `identify`: `scripts/run_identification_pipeline.py` または `scripts/run_vehicle_identification.py`

## profile の役割
- `paths`: route / weather / maps / schedule
- `runtime`: dashboard / forecast 時刻解釈
- `simulation`: offline sim
- `measurement`: 実測収集
- `identification`: raw 入力と output
- `live`: weather / autocal / command bridge / WiFi / wind model
- `model`: 質量, CdA, Crr, battery, PV
- `mpc`: 上位 / 下位 planner の horizon と重み

## 物理モデル
- 車輪機械出力:
  - `P_mech = ((1/2) rho CdA (v+w)^2 + m g Crr cos(theta) + m g sin(theta)) v`
- PV:
  - `P_pv = eta_panel(G,Tc) eta_mppt(G,Tc) A_pv G`
- パック:
  - `P_pack = P_drive_dc - P_regen_dc + P_aux - P_pv`
  - 走行中・日中停車 `P_aux = P_aux_stopped = 20.896 W`、日射20 W/m2以下の夜間 `P_aux_night = 0 W`
- SoC 更新:
  - `z[k+1] = z[k] - eta_chg(I[k]) * I[k] * dt / (3600 Q_nom)`
  - `Vp[k+1] = exp(-dt/tau_p) Vp[k] + (1-exp(-dt/tau_p)) Rp I[k]`
  - `V[k] = OCV(z[k]) - I[k] R0[k] - Vp[k]`
- 向かい風:
  - `w_head = u cos(phi - psi)`

## fitting の流れ
1. raw log を正規化し、距離アンカーと weather を対応づける
2. grounded base maps を作る
3. PV fit
4. battery fit
5. motion fit
6. joint replay refinement
7. battery 1-RC polarization fit
8. `profile.model.*`, `profile.paths.*`, map CSV へ書き戻す

## WiFi 文字列通信
- 推奨: UTF-8 UDP JSON
- vehicle 例:
  - `{"type":"vehicle_state","speed_kmh":72.3,"soc":0.83,"batt_temp_c":34.2,"batt_current_a":8.5,"batt_voltage_v":97.6,"solar_power_w":410.0,"lat":...}`
- chase 例:
  - `{"type":"chase_state","speed_kmh":74.0,"lat":...,"wind_speed_ms":6.5,"wind_dir_deg":121.0,"course_deg":176.0}`
- planner 応答例:
  - `{"type":"planner_command","planner":{"speed_cmd_kmh":68.0,"upper_speed_cmd_kmh":69.0,"drive_mode":"eco"}}`
- `key=value` 形式も受理
- 参考:
  - `scripts/wifi_vehicle_sender_example.py`
  - `scripts/wifi_chase_sender_example.py`
  - `templates/network/esp32_planner_receiver_example.ino`

## 現在の fitted 例
- 参照:
  - `project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source/profile.yaml`
  - `docs/OCV_Rint_complete_visual_report.html`
- 代表値:
  - `m = 235.0`
  - `CdA = 0.111167`
  - `Crr = 0.006262`
  - `P_aux = 21.021 W`
  - `P_aux_stopped = 21.021 W`
  - `P_aux_night = 0 W`
  - `E_nom_Wh = 3011.000`, `Q_nom_Ah = 33.000`
  - `r_polarization_ohm = 0.084252`, `polarization_tau_sec = 73.595072`
  - `r_line_ohm = 0.008289`
  - `panel_gain = 0.712687`
  - `drive_eff_scale = 1.034296`
  - `rint_scale = 0.900000`
- vehicle-conditional replay:
  - clean power RMSE `201.344 W`, clean voltage RMSE `0.968 V`
  - 2830.689 km terminal SoC error `+0.6821 percentage point`
  - same-point loaded-voltage error `+1.574442 V`
- weather/PV end-to-end replay:
  - clean power RMSE `246.088 W`, clean voltage RMSE `2.113 V`
- release status:
  - `research_only_not_pulse_certified`
  - independent rested OCV and sub-second multi-SOC/multi-temperature pulse evidence is absent
  - the MLE35 Rint shape candidate was rejected; the grounded legacy Rint surface remains adopted
  - old MLE15 speed plans and finite-grid certificates are not inherited by MLE35
  - `production_live_allowed = false`

## 典型コマンド
```powershell
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action build
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action forecast
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action simulate -Profile project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source/profile.yaml
python scripts/run_vehicle_identification.py --profile project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source/profile.yaml --quality ultra
python scripts/generate_ocv_rint_complete_visual_report.py --profile project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source/profile.yaml --output-html docs/OCV_Rint_complete_visual_report.html
```

有限方策全列挙をSlurm Linuxサーバーで行う場合は、GPUではなくCPU fork並列を使う。

```bash
sbatch --export=ALL,PYTHON_BIN=$HOME/.venvs/solar-mpc/bin/python,CERT_WORKERS=16 \
  scripts/run_solar_fullsim_cpu.sbatch \
  project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source/profile.yaml
```

終了後はprofile固有の出力ディレクトリ全体を回収する。MLE35については新しい
有限集合証明と全model-validation gateが得られるまで本番採用しない。

## 関連成果物
- PDF 本体: `docs/solar_all_in_one_manual/solar_all_in_one_manual.pdf`
- TeX 本体: `docs/solar_all_in_one_manual/solar_all_in_one_manual.tex`
- 旧 flow workbook: `docs/flow_workbook/solar_package_flow_workbook.pdf`
