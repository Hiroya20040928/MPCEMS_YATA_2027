# 配布範囲とチュートリアル

**最初に読む取扱説明書:** `docs/operations/mpcems_product_manual_ja.pdf`
編集可能な詳細版: `docs/operations/README_ja.md`

このreleaseには、従来から保守されているMPC、simulation、live通信の基礎機能を収録しています。
同梱MLE15プロファイルは研究再現用であり、本番昇格済みモデルではありません。
MLE35以降のpromotion、GPU速度計画探索、mesh convergence、GPU acceptanceなど、
まだ実運用昇格していない機能は安全停止型ダミーです。通常実行は終了コード2となり、
成功を偽装しません。対象一覧は `config/release_feature_status.yaml` を確認してください。

日本語の合成データチュートリアルは、実車やネットワークへ接続せず、本番起動直前までの
ファイル関係とコマンド順を確認します。

```powershell
.\Tutorial.ps1 -Action init
.\Tutorial.ps1 -Action run-all
.\Tutorial.ps1 -Action status
.\Tutorial.ps1 -Action reset
```

教材は `docs/tutorial/solar_mpc_tutorial_ja.pdf`、入力一式は
`tutorial/assets/tutorial_project/` にあります。`reset` 後、YATA版はチュートリアル開始前の
MLE15同梱状態へ戻ります。MLE15の高精度gateがfalseである点は従来どおりで、本番採用を意味しません。

既知諸元、センサ、同定、route、予報、停止、schedule、map、履歴SILS、Pi設定の
全雛形と記入例は`templates/README_ja.md`にあります。同梱完全性は
`templates/input_template_manifest.yaml`と自動テストで確認します。

## 新規車両プロジェクトを作る

雛形フォルダを手作業で複製せず、リポジトリ直下で次を実行します。
YATA既存profileや同名projectは上書きされません。

```powershell
.\SolarSim.ps1 -Action project-init `
  -ProjectName MY_CAR `
  -VehicleId CAR-001 `
  -EventName "BWSC 2027" `
  -ProjectTimezone Australia/Darwin `
  -EventStartUtc 2027-08-24T22:30:00Z `
  -RaceKm 3035.5

$P = "project_packages/MY_CAR/profile.yaml"
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase all
```

作成直後の`readiness`は未入力を列挙して終了コード2になるのが正常です。
`outputs/readiness/latest_project_readiness.json`と日本語Markdownを上から解消します。
`REPLACE_ME`、空schedule、不完全な時刻と距離の予報格子は合格しません。

BWSC2025実走ログをproduction UDP経路へ手動投入する時系列SILSは、
`project_packages/bwsc2025_time_travel_sils/README.md`を工程1から順番に実行します。
完全版取扱説明書は `docs/operations/bwsc2025_time_travel_sils_manual_ja.pdf` です。
実測スロットルと実測SoCがない範囲を偽装せず、MPC再計算値と回顧SoCとして明示します。

# MPCEMS YATA solar-car energy management

This repository is the ROS 2 energy-management package for YATA. It covers
vehicle identification, full-race simulation, hierarchical MPC, live WiFi
telemetry, command transmission, logging, weather correction, and a one-screen
dashboard. PASSO and magnetic-coupler work are not part of the solar-only
distribution.

## Is this MPC?

Yes. The runtime controller is hierarchical model predictive control.

1. The upper planner solves a nonlinear, distance-domain prediction problem
   over the remaining race. Its state includes distance, time, SoC, and battery
   temperature. Its manipulated variable is the speed plan. Route, weather,
   drive windows, stops, voltage/current limits, and efficiency maps are
   predicted through the vehicle model.
2. The lower planner runs at 1 Hz and tracks the upper speed reference while
   penalizing command movement and respecting rate limits.
3. In live operation the horizon is shifted and solved again after measurements
   or forecasts are updated. This is the receding-horizon MPC behavior.
4. A profile with <code>upper_replan_sec: 0</code> performs one full-race
   optimization in an offline simulation. It uses the same MPC prediction
   model, but it is not an hourly receding-horizon replay.

The upper numerical solver uses a bounded global candidate search followed by
local L-BFGS-B refinement. The outer self-learning tool uses CEM to tune the
upper objective weights; it is not the 1 Hz controller itself.

## One-command entry

Run these commands in Windows PowerShell from the repository root:

The bundled MLE15 profiles are simulation references only. Replace
`<independently-approved-profile.yaml>` only after the independent validation,
full replay, communications-safety, shadow-road, and two-person release gates pass.

    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action build
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action project-init -ProjectName MY_CAR -VehicleId CAR-001
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action readiness -Profile project_packages/MY_CAR/profile.yaml -ReadinessPhase all
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action simulate -Profile project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action fit -Profile project_packages/bwsc2027_template/profile.yaml
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action learn -Profile project_packages/bwsc2027_template/profile.yaml
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action audit
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action package
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action blank
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Mode live_wifi -Action up -Profile <independently-approved-profile.yaml>
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Mode live_wifi -Action status
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Mode live_wifi -Action graph
    powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Mode live_wifi -Action stop

<code>SolarSim.ps1</code> forwards the action, mode, and profile into WSL and
calls <code>scripts/solar_control.sh</code>. The shell script builds the ROS 2
workspace or dispatches to the matching launch/script entry.

## Modes and outputs

| Action or mode | Main entry | What runs | Main output |
|---|---|---|---|
| <code>project-init</code> | <code>scripts/create_vehicle_project.py</code> | Blank projectを非破壊生成し車両ID、timezone、開始UTC、距離を設定 | project manifest、初回readiness JSON/Markdown |
| <code>readiness</code> | <code>scripts/check_vehicle_project_readiness.py</code> | known、identify、plan、race、SILSの入力契約を段階別検査 | versioned/latest readiness JSON/Markdown |
| <code>simulate</code> | <code>scripts/solar_sim.py</code> | Full-race upper optimization and replay | versioned summary CSV, detail CSV, upper-plan CSV, HTML, manifest JSON |
| <code>sim</code> | <code>launch/solarcar_sim.launch.py</code> | GPS/state simulation, MPC, dashboard | ROS topics, dashboard, runtime logs |
| <code>measure</code> | <code>launch/solar_measurement.launch.py</code> | distance, grade, logger, dashboard | measurement CSV and route data |
| <code>live</code> | <code>launch/solar_race_live.launch.py</code> | weather, autocalibration, MPC, command bridge, logger, dashboard | 1 Hz commands and live CSV |
| <code>live_wifi</code> | <code>launch/solar_race_live_wifi.launch.py</code> | live mode plus telemetry text and wind correction | UDP input/output, ROS topics, corrected weather CSV |
| <code>forecast</code> | <code>scripts/fetch_weather_forecast.py</code> | route/time weather acquisition | forecast CSV selected by profile |
| <code>identify</code> | <code>scripts/run_identification_pipeline.py</code> | template measurement-map fitting | fitted maps and YAML |
| <code>fit</code> | <code>scripts/run_vehicle_identification.py</code> | segmented PV, battery, motion, map shape, and replay MLE | adopted maps, fit summary YAML, PDF |
| <code>learn</code> | <code>scripts/tune_upper_planner_weights.py</code> | CEM objective-weight search and multi-fidelity validation | TensorBoard log, trial CSV, tuned profile, PDF |
| <code>audit</code> | inventory, static audit, pytest | source/package contract verification | inventory CSV, audit JSON/Markdown, test result |
| <code>package</code> / <code>blank</code> | release builders | solar-only fitted copy / functionally equal empty copy | validated export directory and manifest |

All simulation outputs are auto-versioned. The stable pointer is the
<code>latest_simulation_run.json</code> in the configured output directory.
Never identify a result only by a generic filename; use the manifest and the
resolved profile saved beside it.

The detail CSV is the energy-balance audit trail, not a reduced plotting file.
Every integration step records raw/corrected PV, panel and MPPT efficiencies,
wheel/DC/pack power, voltage/current/OCV, internal and line resistance, Joule
losses, aerodynamic/rolling/grade forces, drive/regen map values, incremental
and cumulative Wh, all active model coefficients, and the exact map paths.

## Package lifecycle

### 1. Prepare measured inputs

Start from <code>project_packages/bwsc2027_template</code> or the blank
distribution. Fill the raw templates under
<code>data/identification/raw</code>:

| Input | Required content |
|---|---|
| drive time series | UTC timestamp, speed, voltage, current, temperature, distance/GNSS, PV power where available |
| battery pulse | current step, loaded/rest voltage, temperature, SoC or capacity anchor |
| battery rest | relaxed OCV, temperature, independent SoC/capacity anchor |
| panel sweep | POA irradiance, cell/ambient temperature, panel and MPPT power |
| GPS track | UTC timestamp, latitude, longitude, altitude, course and distance |
| weak-current loads | subsystem state and measured auxiliary power |

Measured manufacturer curves and official tests belong under the evidence
directory. A grounded base map must be generated from those sources before
small MLE scale/shape corrections are accepted. The evidence record for mle13
is <code>data/identification/evidence/grounded_map_sources.yaml</code> inside
the fitted project package.

### 2. Identify the vehicle

Run:

    python scripts\run_vehicle_identification.py --profile project_packages\bwsc2027_template\profile.yaml

The pipeline normalizes logs, aligns route and weather, builds grounded base
maps, fits PV and cell temperature, fits battery OCV/Rint/capacity, fits
CdA/Crr/drive losses, and performs joint segmented replay validation. Accepted
values are written to the project profile and its adopted map paths. The
machine-readable result is
<code>outputs/identification/*_generic_fit_summary.yaml</code>.

Do not call a model high precision from the training residual alone. The MLE15
conditional replay, which uses measured PV to isolate vehicle coefficients,
has clean power/voltage RMSE of 277.370 W / 0.964 V. Its terminal SoC error is
0.653 percentage point. The route-weather and PV model end-to-end replay has
335.081 W / 5.564 V. At 2831 km, loaded-voltage,
team-reported remaining energy, and day-6 pack-energy integration imply SoC
values 0.3143, 0.4434, and 0.4608. This 14.64 percentage-point conflict means
the high-precision gate is explicitly false until synchronized BMS coulomb
count, rested OCV/temperature, MPPT state, and measured POA irradiance are
available.

### 3. Add race environment

Set the route, speed limits, drive schedule, control stops, timezone, race
distance, and weather path in <code>profile.yaml</code>. Forecast rows must
cover the entire simulated UTC interval. Live weather is fetched at the chase
GNSS position and saved before correction; wind correction writes a second
versioned CSV.

### 4. Run pre-race simulation

Use <code>SolarSim.ps1 -Action simulate</code>. Confirm:

- the manifest says <code>finish_reached: true</code>;
- SoC remains within the configured floor/ceiling;
- no voltage/current limit is violated;
- drive windows and stops match the regulations;
- speed does not oscillate or remain needlessly low while SoC is clipped at
  its upper bound;
- nominal, upper-risk, and lower-risk plans are not mixed.
- <code>adoption_gate_pass</code> is true. This requires finish, terminal SoC
  band, predicted mission feasibility, solver success, complete finite-library
  enumeration, and prediction/execution terminal-SoC agreement within the
  configured tolerance.

The nominal plan uses the most likely weather without a growing uncertainty
reserve. Risk bands belong in separate upper/lower scenario outputs.

For a large finite-policy certificate on a Slurm Linux server, use the bundled
CPU job script from the repository root:

    sbatch --export=ALL,PYTHON_BIN=$HOME/.venvs/solar-mpc/bin/python,CERT_WORKERS=16 scripts/run_solar_fullsim_cpu.sbatch project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml

The job does not need a GPU. It sets each BLAS library to one thread and uses
`CERT_WORKERS` independent fork processes. Always copy back the complete
profile-specific output directory and verify `adoption_gate_pass`, candidate
count, nonfinite count, and prediction/execution SoC synchronization.

### 5. Live architecture (not an approval to operate)

The live WiFi cycle is:

1. A Raspberry Pi sends UTF-8 UDP JSON or key-value text to the configured
   inbound port.
2. <code>telemetry_text_bridge_node.py</code> validates timestamps/ranges,
   filters speed, battery and wind, and publishes ROS 2 topics.
3. Distance and grade nodes update route state.
4. Weather and wind nodes update the predicted environment.
5. The upper MPC replans at the configured interval; the lower MPC produces a
   1 Hz reference.
6. <code>speed_command_bridge_node.py</code> applies timeout, startup hold,
   low-pass filtering, acceleration/deceleration limits, deadband, quantization,
   and mode hold.
7. The command is published to ROS and optionally sent as UTF-8 UDP text.
8. Logger and dashboard consume the same topics and timestamps.

Vehicle sender example:

    {"type":"vehicle_state","timestamp_utc":"2027-08-28T01:23:45Z","speed_kmh":72.3,"soc":0.83,"batt_temp_c":34.2,"batt_current_a":8.5,"batt_voltage_v":97.6,"solar_power_w":410.0}

Chase sender example:

    {"type":"chase_state","timestamp_utc":"2027-08-28T01:23:45Z","lat":-22.0,"lon":133.0,"speed_kmh":71.9,"wind_speed_ms":6.5,"wind_dir_deg":121.0,"course_deg":176.0}

Microcontroller and Raspberry Pi examples are in
<code>scripts/wifi_vehicle_sender_example.py</code>,
<code>scripts/wifi_chase_sender_example.py</code>, and
<code>templates/network</code>.

## Time and synchronization contract

Every producer must send UTC timestamps. Local race time is only a schedule and
display conversion. The following contracts are enforced or tested:

- Raspberry Pi clocks must be synchronized by NTP/chrony before launch;
- WiFi packets without a valid <code>timestamp_utc</code> or
  <code>ts_unix</code> are rejected by default;
- packets older than 5 s, more than 2 s in the future, duplicated, or received
  out of source-time order are rejected before any filter or ROS topic update;
- accepted solar/chase source times are logged separately from receive time,
  and accepted GNSS messages retain the sender timestamp;
- speed, distance, and battery measurements have independent timeout limits;
- physically impossible speed/distance jumps are rejected;
- filtered measurements use configured time constants and rate limits;
- forecast timestamps use the profile timezone and are reloaded atomically;
- ISO timestamps with and without fractional seconds may be mixed in one CSV;
  all runtime and report parsers use mixed-format parsing, and generated
  <code>time_local</code> columns are tested for missing values;
- night waits are integrated in at most 600 s pieces so dawn weather/solar is
  not represented by one evening sample;
- active auxiliary load is added on the electrical side, not divided by motor
  efficiency;
- <code>P_aux=21.178 W</code> applies while driving and
  <code>P_aux_stopped=21.178 W</code> conservatively applies at daytime stops;
- <code>P_aux_night=0 W</code> applies below the YAML-configurable 20 W/m2
  irradiance threshold because the team turns the auxiliaries off at night;
- every run saves a resolved profile and versioned manifest.

The two initial SoC values in the fitted example have different purposes and
must never overwrite each other. <code>simulation.soc0=0.98</code> is the
operational start state for a no-trouble race simulation. By contrast,
<code>identification.fitted_replay_soc0=0.966219</code> is a latent state estimated
only to reproduce the first sample of the historical segmented log. Earlier
output that appeared to start near 81--86% was caused by copying the latter
into the former; the identification writer and its regression test now keep
them separate.

## Current MLE15 vehicle model

The current fitted example is
<code>project_packages/bwsc2025_fitted_mle13_grounded_segmented</code>.

| Parameter | Current value |
|---|---:|
| mass | 235.0 kg |
| CdA | 0.105868 m2 |
| Crr | 0.007171 |
| driving auxiliary power | 20.896 W |
| daytime stopped auxiliary power | 20.896 W |
| night auxiliary power | 0 W |
| nominal battery energy | 3011.000 Wh |
| nominal battery charge | 33.000 Ah |
| polarization resistance | 0.081748 ohm |
| polarization time constant | 59.971 s |
| PV area | 6.0 m2 |
| max discharge current | 40.0 A |

The current active maps and their provenance are summarized in
<code>outputs/reports/current_maps_and_coefficients.md</code> and the generic
fit summary. They include drive eco/power maps, regen eco/power maps,
temperature/SoC Rint, OCV-SoC, panel efficiency, and MPPT efficiency.

The earlier night-aux-corrected L-BFGS run (148.478 h, final SoC 0.3755) is a
legacy comparison only. It reached an iteration limit and is not the current
optimality claim. The current no-trouble experiment uses the MLE15 conditional
vehicle model, the full 3026.9 km course, four speed controls, and exhaustive
evaluation of all 10,000 points in the declared ten-level finite speed grid.
The accepted finite-grid policy is `[70, 70, 70, 67] km/h`; it finishes in
123.095 h at SoC 0.107098. At 2831 km it has SoC 0.432303 and continues to the
finish. The manifest records zero nonfinite candidates, a prediction/execution
terminal-SoC error of -0.001592, and `adoption_gate_pass=true`.
Continuous SHGO refinement is reported separately and is never described as an
unconditional proof over the continuous domain. The accepted run and exact
certificate scope are recorded in
<code>project_packages/bwsc2025_fitted_mle13_grounded_segmented/outputs/reports/profile_mle15_fastest_certified_fit_fullsim_report.pdf</code>.

## Source structure

| Path | Responsibility |
|---|---|
| <code>mpc_solarcar/model.py</code> | vehicle, PV, efficiency-map, battery IV, SoC and thermal model |
| <code>mpc_solarcar/mpc_node.py</code> | upper distance MPC and lower 1 Hz MPC |
| <code>mpc_solarcar/solar_state_node.py</code> | simulated state propagation using the drive schedule |
| <code>mpc_solarcar/telemetry_text_bridge_node.py</code> | WiFi text parsing, validation, filtering, ROS topic publication |
| <code>mpc_solarcar/speed_command_bridge_node.py</code> | safe command filtering, rate limiting and UDP output |
| <code>mpc_solarcar/weather_fetch_node.py</code> | live forecast acquisition |
| <code>mpc_solarcar/wind_correction_node.py</code> | measured wind correction and uncertainty |
| <code>mpc_solarcar/solar_autocal_node.py</code> | bounded online solar/drive/aux calibration |
| <code>mpc_solarcar/distance_node.py</code> | measured-speed distance integration |
| <code>mpc_solarcar/grade_node.py</code> | GNSS/altitude grade estimation |
| <code>mpc_solarcar/solar_logger_node.py</code> | synchronized solar telemetry, planner, calibration, WiFi, and safety CSV |
| <code>mpc_solarcar/solar_preflight_node.py</code> | solar telemetry/planner freshness and system health |
| <code>mpc_solarcar/dashboard_node.py</code> | compact browser dashboard and API |
| <code>scripts/solar_sim.py</code> | versioned offline full-race simulation |
| <code>scripts/run_vehicle_identification.py</code> | generic segmented MLE and report |
| <code>scripts/tune_upper_planner_weights.py</code> | reference-free outer CEM tuning and TensorBoard |
| <code>scripts/dashboard_demo_server.py</code> | deterministic training telemetry for the real dashboard UI |
| <code>scripts/create_solarcar_only_package.py</code> | solar-only release builder |
| <code>scripts/create_solarcar_blank_package.py</code> | functionally equivalent empty project builder |

The exhaustive generated audit is in
<code>docs/package_inventory/package_source_inventory.csv</code>. It records
all source/config assets, AST symbols, ROS topic literals, line counts,
bytes, and SHA-256. The generated workspace snapshot records every file, including
historical evidence and generated results.

## Manuals

- <code>docs/solar_all_in_one_manual/solar_all_in_one_manual.pdf</code>:
  integrated operation, fitting, communication, and model manual.
- <code>docs/flow_workbook/solar_package_flow_workbook.pdf</code>:
  mode-by-mode package flow.
- <code>docs/complete_flow_workbook</code>:
  separate question book, answer sheet, and worked solutions covering one
  complete live cycle, map interpolation, vehicle energy, battery IV, upper
  CEM/L-BFGS-B, finite-grid certification, lower MPC, command filtering, MLE,
  and saved outputs.
- <code>docs/mle_hand_calculation_workbook</code>:
  separate question book, answer sheet, and worked solutions for Gaussian and
  Huber losses, grounded-map correction, PV/motion/battery fitting, joint MLE,
  terminal anchors, multi-start selection, and profile deployment.
- <code>docs/deployment_operation_manual/solar_mpc_deployment_operation_manual.pdf</code>:
  Japanese step-by-step installation and all-mode operating manual from GitHub
  ZIP download through Windows/Ubuntu setup, Raspberry Pi protocol, race-day
  release gate, recovery, and output traceability.
- <code>docs/package_inventory</code>:
  generated source and workspace audit records.

## Distribution packages

Run:

    python scripts\create_solarcar_only_package.py --force
    python scripts\create_solarcar_blank_package.py --force

The solar-only distribution keeps the current MLE15 fitted example and all operating
functions while removing PASSO, magnetic-coupler, build/install/log, and old
fitted generations. The blank distribution keeps the same code and manuals but
contains only empty vehicle/race templates. Both builders emit a manifest and
must be rerun after code, profile, map, or report changes.

## Release gate

Before BWSC operation, run unit tests, build under the target ROS 2
distribution, start each mode, export a real rqt graph while nodes are alive,
perform UDP loopback and stale-packet tests, run a full-course simulation, and
complete a shadow-mode road test. A successful offline CSV alone is not an
operational safety guarantee.
