# Solar package static audit

- Generated UTC: 2026-07-26T06:43:04.056075+00:00
- Python files parsed: 103
- PASS/WARN/ERROR: 49/0/0

| Result | Check | Path | Detail |
|---|---|---|---|
| PASS | python_parse | . | 103 Python files parsed |
| PASS | launch_entrypoint | mpc_solarcar/dashboard_node.py | dashboard_node -> mpc_solarcar.dashboard_node:main |
| PASS | launch_entrypoint | mpc_solarcar/distance_node.py | distance_node -> mpc_solarcar.distance_node:main |
| PASS | launch_entrypoint | mpc_solarcar/gps_sim_node.py | gps_sim_node -> mpc_solarcar.gps_sim_node:main |
| PASS | launch_entrypoint | mpc_solarcar/grade_node.py | grade_node -> mpc_solarcar.grade_node:main |
| PASS | launch_entrypoint | mpc_solarcar/historical_telemetry_replay_node.py | historical_telemetry_replay_node -> mpc_solarcar.historical_telemetry_replay_node:main |
| PASS | launch_entrypoint | mpc_solarcar/mpc_node.py | mpc_node -> mpc_solarcar.mpc_node:main |
| PASS | launch_entrypoint | mpc_solarcar/race_supervisor_node.py | race_supervisor_node -> mpc_solarcar.race_supervisor_node:main |
| PASS | launch_entrypoint | mpc_solarcar/solar_autocal_node.py | solar_autocal_node -> mpc_solarcar.solar_autocal_node:main |
| PASS | launch_entrypoint | mpc_solarcar/solar_logger_node.py | solar_logger_node -> mpc_solarcar.solar_logger_node:main |
| PASS | launch_entrypoint | mpc_solarcar/solar_preflight_node.py | solar_preflight_node -> mpc_solarcar.solar_preflight_node:main |
| PASS | launch_entrypoint | mpc_solarcar/solar_state_node.py | solar_state_node -> mpc_solarcar.solar_state_node:main |
| PASS | launch_entrypoint | mpc_solarcar/speed_command_bridge_node.py | speed_command_bridge_node -> mpc_solarcar.speed_command_bridge_node:main |
| PASS | launch_entrypoint | mpc_solarcar/telemetry_text_bridge_node.py | telemetry_text_bridge_node -> mpc_solarcar.telemetry_text_bridge_node:main |
| PASS | launch_entrypoint | mpc_solarcar/weather_fetch_node.py | weather_fetch_node -> mpc_solarcar.weather_fetch_node:main |
| PASS | launch_entrypoint | mpc_solarcar/wind_correction_node.py | wind_correction_node -> mpc_solarcar.wind_correction_node:main |
| PASS | solar_scope | . | solar launch/runtime sources contain no PASSO, magnetic, OBD, MAF, or fuel dependency |
| PASS | soc_contract | config/solar/bwsc_2027_demo.yaml | soc0=0.95 <= soc_max=1.0 |
| PASS | aux_contract | config/solar/bwsc_2027_demo.yaml | driving/day-stop=0.0 W, night=0 W |
| PASS | wifi_time_contract | config/solar/bwsc_2027_demo.yaml | UTC required; age/future/order gates enabled |
| PASS | soc_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile.yaml | soc0=0.98 <= soc_max=0.98 |
| PASS | aux_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile.yaml | driving/day-stop=20.896 W, night=0 W |
| PASS | wifi_time_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile.yaml | UTC required; age/future/order gates enabled |
| PASS | soc_state_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile.yaml | charge SoC with Q_nom_Ah=33.0 |
| PASS | full_course_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile.yaml | full course=3026.9 km |
| PASS | soc_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_dcir_uncertain_terminal.yaml | soc0=0.98 <= soc_max=0.98 |
| PASS | aux_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_dcir_uncertain_terminal.yaml | driving/day-stop=20.896 W, night=0 W |
| PASS | wifi_time_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_dcir_uncertain_terminal.yaml | UTC required; age/future/order gates enabled |
| PASS | soc_state_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_dcir_uncertain_terminal.yaml | charge SoC with Q_nom_Ah=33.0 |
| PASS | full_course_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_dcir_uncertain_terminal.yaml | full course=3026.9 km |
| PASS | soc_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml | soc0=0.98 <= soc_max=0.98 |
| PASS | aux_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml | driving/day-stop=20.896 W, night=0 W |
| PASS | wifi_time_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml | UTC required; age/future/order gates enabled |
| PASS | soc_state_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml | charge SoC with Q_nom_Ah=33.0 |
| PASS | full_course_contract | project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml | full course=3026.9 km |
| PASS | soc_contract | project_packages/bwsc2027_template/profile.yaml | soc0=0.95 <= soc_max=1.0 |
| PASS | aux_contract | project_packages/bwsc2027_template/profile.yaml | driving/day-stop=0.0 W, night=0 W |
| PASS | wifi_time_contract | project_packages/bwsc2027_template/profile.yaml | UTC required; age/future/order gates enabled |
| PASS | soc_contract | project_packages/other_template/profile.yaml | soc0=0.95 <= soc_max=1.0 |
| PASS | aux_contract | project_packages/other_template/profile.yaml | driving/day-stop=0.0 W, night=0 W |
| PASS | wifi_time_contract | project_packages/other_template/profile.yaml | UTC required; age/future/order gates enabled |
| PASS | soc_contract | project_packages/bwsc2025_time_travel_sils/profile.yaml | soc0=0.95 <= soc_max=1.0 |
| PASS | aux_contract | project_packages/bwsc2025_time_travel_sils/profile.yaml | driving/day-stop=0.0 W, night=0 W |
| PASS | wifi_time_contract | project_packages/bwsc2025_time_travel_sils/profile.yaml | UTC required; age/future/order gates enabled |
| PASS | blank_template | project_packages/bwsc2027_template | 14 route/weather/map/replay files are schema-only |
| PASS | blank_template | project_packages/other_template | 14 route/weather/map/replay files are schema-only |
| PASS | release_feature_ledger | config/release_feature_status.yaml | 23 unreleased roles have fail-closed placeholders |
| PASS | tutorial_skeleton | tutorial | Japanese TeX/PDF guide, runner, and complete synthetic project are present |
| PASS | vehicle_project_onboarding | project_packages | non-destructive project initializer, readiness gate, contracts, and both blank projects are present |
