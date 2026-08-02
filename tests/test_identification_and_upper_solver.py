import json

import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

import mpc_solarcar.model as model_module
import scripts.build_bwsc2025_fitted_package as fitted_package_module
from mpc_solarcar.model import Params, SolarCarModel
from mpc_solarcar.upper_cost import UpperCostConfig, upper_stage_cost, upper_terminal_cost
from mpc_solarcar.upper_solver import hybrid_bounded_minimize
from scripts.build_bwsc2025_fitted_package import (
    BATTERY_CELL_AC_IMPEDANCE_OHM,
    BATTERY_E_NOM_MAX_WH,
    BATTERY_E_NOM_MIN_WH,
    BATTERY_ETA_CHARGE_MIN,
    BATTERY_RINT_SCALE_MAX,
    BATTERY_RINT_SCALE_MIN,
    BATTERY_RLINE_MAX_OHM,
    BATTERY_RLINE_MIN_OHM,
    BatteryFitResult,
    MotionFitResult,
    PvFitResult,
    apply_ocv_offset_summary,
    battery_soc_step,
    build_grounded_ocv_curve,
    build_grounded_rint_map,
    dcir_observations,
    finite_optimizer_candidate,
    fit_ocv_offset_summary,
    make_battery_starts,
    make_motion_starts,
    motion_power_prediction,
    robust_segment_anchor_soc,
    terminal_anchor_sigma,
)
from scripts.build_fastest_certified_profile import build_profile as build_fastest_certified_profile
from scripts.assess_terminal_soc_consistency import random_effects_fusion, summarize_channels
from scripts.generate_fit_fullsim_report import (
    build_daily_progress_comparison,
    build_human_mpc_distance_comparison,
    day_block_bootstrap_rmse,
    locate_fit_summary,
    locate_fullsim_manifest,
)
from scripts.solar_sim import choose_integration_step_seconds
from scripts.run_vehicle_identification import (
    apply_actual_event_annotations,
    apply_fit_to_cfg,
    apply_battery_polarization,
    apply_sensor_quality_annotations,
    condition_vehicle_fit_on_measured_pv,
    fit_battery_polarization,
    neutralize_identification_scalars,
    polarization_current_trace,
    resolve_fit_plan,
    resolve_identification_output_layout,
    truncate_at_retire_event,
    write_replay_csv,
)
from scripts.tune_upper_planner_weights import canonical_runtime_weights, set_nested_value


ROOT = Path(__file__).resolve().parents[1]


def test_iteration_limited_optimizer_keeps_its_finite_final_iterate():
    class Result:
        success = False
        x = np.array([0.25, 0.75], dtype=float)

    candidate, used = finite_optimizer_candidate(Result(), np.array([0.0, 0.0]))
    assert used is True
    np.testing.assert_allclose(candidate, [0.25, 0.75])


def test_invalid_optimizer_iterate_falls_back_safely():
    class Result:
        success = False
        x = np.array([np.nan, 0.75], dtype=float)

    candidate, used = finite_optimizer_candidate(Result(), np.array([0.1, 0.2]))
    assert used is False
    np.testing.assert_allclose(candidate, [0.1, 0.2])


def test_identification_scalars_are_neutralized_before_refitting():
    model = SolarCarModel.__new__(SolarCarModel)
    model.p = Params(
        panel_gain=1.2,
        drive_eff_scale=1.1,
        regen_eff_scale=0.8,
        rint_scale=3.5,
    )
    model.aux_power_override_w = 42.0
    neutralize_identification_scalars(model)
    assert model.p.panel_gain == 1.0
    assert model.p.drive_eff_scale == 1.0
    assert model.p.regen_eff_scale == 1.0
    assert model.p.rint_scale == 1.0
    assert model.aux_power_override_w is None


def test_historical_replay_is_truncated_at_authoritative_retirement():
    frame = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(
                ["2025-08-29T05:15:55Z", "2025-08-29T05:16:00Z", "2025-08-29T05:16:05Z"],
                utc=True,
            ),
            "s_km": [2830.9, 2831.0, 2831.0],
        }
    )
    payload = {
        "events": [
            {
                "kind": "retire_event",
                "start_local": "2025-08-29T14:46:00",
                "timezone": "Australia/Darwin",
            }
        ]
    }
    result = truncate_at_retire_event(frame, payload)
    assert len(result) == 2
    assert result["time_utc"].iloc[-1] == pd.Timestamp("2025-08-29T05:16:00Z")


def test_dcir_observation_uses_local_delta_v_over_delta_i():
    current = np.array([0.0, 2.0, 5.0, 1.0], dtype=float)
    frame = pd.DataFrame(
        {
            "day": [1, 1, 1, 1],
            "time_utc": pd.date_range("2025-01-01", periods=4, freq="5s", tz="UTC"),
            "dt_sec": [5.0] * 4,
            "battery_current_a": current,
            "battery_voltage_v": 100.0 - 0.2 * current,
            "exclude_voltage_fit": [False] * 4,
        }
    )
    indices, observed = dcir_observations(frame)
    assert len(indices) == 3
    np.testing.assert_allclose(observed, 0.2, atol=1.0e-12)


def test_battery_soc_step_uses_coulomb_counting_not_terminal_voltage_energy():
    # 3011 Wh corresponds to 33 Ah for the documented 25s6p battery.
    discharged = battery_soc_step(0.8, 33.0, 3600.0, 3011.0, 0.99)
    charged = battery_soc_step(0.2, -33.0, 3600.0, 3011.0, 0.99)

    assert discharged == pytest.approx(-0.2, abs=1.0e-12)
    assert charged == pytest.approx(1.19, abs=1.0e-12)


def test_runtime_soc_step_uses_declared_pack_ah_for_ocv_soc():
    model = SolarCarModel.__new__(SolarCarModel)
    model.p = Params(Q_nom_Ah=33.0, E_nom_Wh=3011.0, eta_charge=0.99)
    model.battery_iv = lambda *_args, **_kwargs: {"I": 33.0}

    # Power is deliberately inconsistent with 3011 W so this distinguishes
    # coulomb counting from the legacy P/E update.
    discharged = model.soc_step(0.8, 3300.0, 3600.0)
    assert discharged == pytest.approx(-0.2, abs=1.0e-12)


def test_runtime_soc_step_preserves_legacy_energy_state_without_pack_ah():
    model = SolarCarModel.__new__(SolarCarModel)
    model.p = Params(Q_nom_Ah=0.0, E_nom_Wh=3000.0)

    discharged = model.soc_step(0.8, 3000.0, 3600.0)
    assert discharged == pytest.approx(-0.2, abs=1.0e-12)


def test_ultra_fit_has_all_declared_battery_and_motion_starts():
    assert len(make_battery_starts(0.92, 0.98)) >= 8
    assert len(make_motion_starts(np.array([0.11, 0.007, 21.0, 1.0, 1.0, 0.1]))) >= 10


def test_battery_polarization_fit_recovers_synthetic_one_rc_branch():
    n = 1200
    tau_sec = float(np.geomspace(10.0, 600.0, 81)[35])
    rng = np.random.default_rng(20260715)
    current = np.repeat(rng.uniform(-8.0, 18.0, n // 20), 20)
    replay = pd.DataFrame(
        {
            "time_utc": pd.date_range("2025-01-01", periods=n, freq="5s", tz="UTC"),
            "day": np.ones(n),
            "s_km": np.linspace(0.0, 20.0, n),
            "battery_current_a_obs": current,
            "battery_current_a_pred": current,
            "battery_voltage_v_pred": np.full(n, 95.0),
            "exclude_voltage_fit": np.zeros(n, dtype=bool),
        }
    )
    state = polarization_current_trace(replay, current_column="battery_current_a_obs", tau_sec=tau_sec)
    replay["battery_voltage_v_obs"] = 95.0 - 0.06 * state

    fitted = fit_battery_polarization(replay)
    corrected = apply_battery_polarization(replay, fitted, current_column="battery_current_a_obs")

    assert fitted["adopted"] is True
    assert fitted["r_polarization_ohm"] == pytest.approx(0.06, rel=1.0e-6)
    assert fitted["tau_sec"] == pytest.approx(tau_sec, rel=1.0e-9)
    assert np.sqrt(np.mean((corrected["battery_voltage_v_obs"] - corrected["battery_voltage_v_pred"]) ** 2)) < 1.0e-9


def test_ocv_shape_fit_is_endpoint_anchored_and_monotonic():
    soc = np.tile(np.linspace(0.1, 0.9, 81), 5)
    voltage_offset = 0.8 * np.sin(np.pi * soc)
    replay = pd.DataFrame(
        {
            "soc_pred": soc,
            "battery_current_a_obs": np.zeros_like(soc),
            "battery_voltage_v_obs": 90.0 + voltage_offset,
            "battery_voltage_v_pred": np.full_like(soc, 90.0),
            "exclude_voltage_fit": np.zeros_like(soc, dtype=bool),
        }
    )
    ocv = pd.DataFrame(
        {
            "soc": np.linspace(0.0, 1.0, 101),
            "ocv_v": 80.0 + 25.0 * np.linspace(0.0, 1.0, 101),
        }
    )

    summary = fit_ocv_offset_summary(replay, ocv)
    corrected = apply_ocv_offset_summary(ocv, summary)

    assert summary["weighted_rmse_after_v"] < summary["weighted_rmse_before_v"]
    assert summary["voltage_offsets_v"][0] == pytest.approx(0.0)
    assert summary["voltage_offsets_v"][-1] == pytest.approx(0.0)
    assert corrected["ocv_v"].iloc[0] == pytest.approx(ocv["ocv_v"].iloc[0])
    assert corrected["ocv_v"].iloc[-1] == pytest.approx(ocv["ocv_v"].iloc[-1])
    assert np.all(np.diff(corrected["ocv_v"]) >= 0.0)


def test_sensor_quality_rejects_voltage_boot_spike_and_subphysical_pack_voltage():
    voltage = [90.0, 90.0, 90.0, 90.0, 79.0, 90.0, 90.0, 90.0, 50.0]
    frame = pd.DataFrame(
        {
            "battery_voltage_v": voltage,
            "battery_current_a": [0.1] * len(voltage),
            "battery_power_w_obs": np.asarray(voltage) * 0.1,
            "dt_sec": [5.0] * len(voltage),
            "exclude_power_fit": [False] * len(voltage),
            "exclude_voltage_fit": [False] * len(voltage),
            "exclude_weather_fit": [False] * len(voltage),
            "exclude_reason": [""] * len(voltage),
        }
    )
    model = SolarCarModel.__new__(SolarCarModel)
    model.p = Params(I_chg_min=-16.5)
    result = apply_sensor_quality_annotations(frame, base_model=model)
    assert bool(result.loc[4, "exclude_voltage_fit"])
    assert "battery_voltage_hampel_spike" in result.loc[4, "exclude_reason"]
    assert bool(result.loc[8, "exclude_voltage_fit"])
    assert bool(result.loc[8, "exclude_power_fit"])
    assert "invalid_pack_voltage_sensor" in result.loc[8, "exclude_reason"]


def test_replay_csv_writer_streams_chunks_without_duplicate_headers(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "time_utc": pd.date_range("2025-01-01", periods=7, freq="5s", tz="UTC"),
            "value": np.arange(7),
        }
    )
    output = tmp_path / "replay.csv"
    write_replay_csv(frame, output, chunk_rows=3)
    loaded = pd.read_csv(output)
    assert len(loaded) == 7
    assert list(loaded["value"]) == list(range(7))
    assert loaded["time_utc"].iloc[-1] == "2025-01-01T00:00:30Z"


def test_bwsc2025_evidence_manifest_uses_grounded_maps_and_uncertain_terminal_anchor():
    package = ROOT / "project_packages" / "bwsc2025_fitted_mle35_expanded_grade_single_source"
    if not package.is_dir():
        pytest.skip("BWSC2025 fitted evidence is intentionally absent from the blank release")
    manifest = yaml.safe_load(
        (package / "data" / "identification" / "identification_manifest.yaml").read_text(
            encoding="utf-8"
        )
    )
    terminal = yaml.safe_load(
        (package / "data" / "identification" / "evidence" / "terminal_anchor.yaml").read_text(
            encoding="utf-8"
        )
    )["terminal_anchor"]
    assert manifest["options"]["use_grounded_base_maps"] is True
    assert terminal["soc_sigma"] > 0.05
    assert terminal["soc_evidence_min"] < terminal["soc_target"] < terminal["soc_evidence_max"]


def test_profile_fit_quality_is_used_when_cli_does_not_override_it():
    assert resolve_fit_plan({"fit_quality": "ultra"}, quality=None)["quality"] == "ultra"
    assert resolve_fit_plan({"fit_quality": "ultra"}, quality="quick")["quality"] == "quick"


def test_random_effects_terminal_soc_fusion_reports_conflict_uncertainty():
    out = random_effects_fusion([0.33, 0.44, 0.51], [0.04, 0.04, 0.04])
    assert out["fusion_channel_count"] == 3
    assert 0.33 < out["random_effects_soc"] < 0.51
    assert out["between_channel_variance_tau2"] > 0.0
    assert out["heterogeneity_i2_pct"] > 0.0
    assert out["random_effects_ci95_min"] < out["random_effects_soc"]
    assert out["random_effects_ci95_max"] > out["random_effects_soc"]


def test_report_fit_summary_is_pinned_to_identification_output_tag(tmp_path: Path):
    package_dir = tmp_path / "vehicle_pkg"
    profile = package_dir / "profile.yaml"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        yaml.safe_dump({"identification": {"output_tag": "mle15"}}),
        encoding="utf-8",
    )
    tagged = (
        package_dir
        / "outputs"
        / "identification"
        / "runs"
        / "mle15"
        / "vehicle_pkg_generic_fit_summary.yaml"
    )
    tagged.parent.mkdir(parents=True)
    tagged.write_text("validation_metrics: {}\n", encoding="utf-8")

    assert locate_fit_summary(package_dir, profile) == tagged
    tagged.unlink()
    with pytest.raises(FileNotFoundError, match="mle15"):
        locate_fit_summary(package_dir, profile)


def test_report_compares_speed_and_daily_progress_without_continuous_soc_claim():
    historical = pd.DataFrame(
        {
            "s_km": [0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 2831.0],
            "speed_kmh": [0.0, 66.0, 68.0, 67.0, 65.0, 64.0, 63.0],
            # The upward jumps intentionally represent segment re-anchoring.
            "soc_pred": [0.95, 0.70, 0.90, 0.60, 0.80, 0.50, 0.43],
            "local_date": ["d1", "d1", "d2", "d2", "d3", "d3", "d4"],
        }
    )
    fullsim = pd.DataFrame(
        {
            "s_km": [0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 2831.0],
            "v_exec_kmh": [0.0, 67.0, 67.0, 67.0, 67.0, 67.0, 67.0],
            "soc": [0.98, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35],
            "local_date": ["d1", "d1", "d2", "d2", "d3", "d3", "d4"],
        }
    )

    by_distance = build_human_mpc_distance_comparison(historical, fullsim, 2831.0)
    assert "depletion_advantage_mpc" not in by_distance.columns
    assert by_distance.iloc[-1]["human_reconstructed_soc"] == pytest.approx(0.43)
    assert by_distance.iloc[-1]["mpc_no_trouble_soc"] == pytest.approx(0.35)

    by_day = build_daily_progress_comparison(historical, fullsim)
    assert list(by_day.columns) == [
        "local_date",
        "human_end_s_km",
        "mpc_end_s_km",
        "mpc_progress_lead_km",
    ]
    assert by_day.iloc[-1]["mpc_progress_lead_km"] == pytest.approx(0.0)


def test_day_block_bootstrap_rmse_is_deterministic_and_brackets_point_estimate():
    frame = pd.DataFrame(
        {
            "local_date": ["d1", "d1", "d2", "d2", "d3", "d3"],
            "residual": [1.0, -1.0, 2.0, -2.0, 3.0, -3.0],
        }
    )
    first = day_block_bootstrap_rmse(frame, "residual", draws=2000, seed=7)
    second = day_block_bootstrap_rmse(frame, "residual", draws=2000, seed=7)
    assert first == second
    assert first["day_blocks"] == 3
    assert first["ci95_min"] <= first["rmse"] <= first["ci95_max"]


def test_planner_integration_never_coarsens_past_execution_or_weather_grid():
    assert choose_integration_step_seconds(600.0, 3600.0) == pytest.approx(600.0)
    assert choose_integration_step_seconds(600.0, 300.0) == pytest.approx(300.0)
    assert choose_integration_step_seconds(10.0, 30.0) == pytest.approx(60.0)


def test_identification_output_tag_is_sanitized_and_versioned(tmp_path):
    layout = resolve_identification_output_layout(
        tmp_path,
        {"identification": {"output_dir": "outputs/identification", "output_tag": "MLE 15/DCIR"}},
    )
    assert layout["tag"] == "MLE_15_DCIR"
    assert layout["run_root"] == tmp_path / "outputs" / "identification" / "runs" / "MLE_15_DCIR"
    assert layout["adopted_maps"] == layout["run_root"] / "adopted_maps"


def test_certified_grid_reports_progress_and_can_disable_shgo():
    events = []
    x, info = hybrid_bounded_minimize(
        lambda u: float(np.sum((u - 0.5) ** 2)),
        np.array([0.0, 0.0]),
        [(0.0, 1.0), (0.0, 1.0)],
        maxiter=0,
        cem_mode="certify",
        shgo_samples=0,
        cert_grid_levels=3,
        progress_callback=events.append,
        cert_progress_interval=2,
    )
    assert info["discrete_global_proof"] is True
    assert info["finite_library_global_proof"] is True
    assert info["selected_no_worse_than_grid"] is True
    assert info["discrete_grid_candidates"] == 9
    assert info["finite_library_candidates"] == info["deterministic_seed_candidates"] + 9
    assert info["discrete_grid_best_x"] == pytest.approx([0.5, 0.5])
    assert info["selected_x"] == pytest.approx([0.5, 0.5])
    assert info["shgo_used"] is False
    assert np.allclose(x, [0.5, 0.5])
    assert events[-1]["stage"] == "finite_grid"
    assert events[-1]["completed"] == events[-1]["total"] == 9


def test_certified_grid_accepts_an_explicit_operational_speed_set():
    _, info = hybrid_bounded_minimize(
        lambda u: float(np.sum((u - 60.0) ** 2)),
        np.array([50.0, 50.0]),
        [(0.0, 100.0), (0.0, 100.0)],
        maxiter=0,
        cem_mode="certify",
        shgo_samples=0,
        cert_grid_levels=0,
        cert_grid_values=[40.0, 60.0, 80.0],
    )
    assert info["discrete_grid_values"] == [40.0, 60.0, 80.0]
    assert info["discrete_grid_candidates"] == 9
    assert info["finite_library_global_proof"] is True


def test_parallel_certified_grid_matches_serial_result_and_order():
    def solve(workers):
        events = []
        x, info = hybrid_bounded_minimize(
            lambda u: float((u[0] - 0.5) ** 2 + (u[1] + 0.5) ** 2),
            np.array([0.0, 0.0]),
            [(-1.0, 1.0), (-1.0, 1.0)],
            maxiter=0,
            cem_mode="certify",
            shgo_samples=0,
            cert_grid_levels=5,
            cert_workers=workers,
            progress_callback=events.append,
            cert_progress_interval=7,
        )
        return x, info, events

    serial_x, serial_info, _ = solve(1)
    parallel_x, parallel_info, events = solve(4)
    np.testing.assert_allclose(parallel_x, serial_x)
    assert parallel_info["discrete_grid_best_fun"] == pytest.approx(
        serial_info["discrete_grid_best_fun"]
    )
    assert parallel_info["discrete_grid_best_x"] == serial_info["discrete_grid_best_x"]
    assert parallel_info["discrete_grid_candidates"] == 25
    assert parallel_info["finite_library_global_proof"] is True
    assert events[-1]["workers"] == 4


def test_battery_builder_does_not_define_a_fixed_dc_resistance_prior():
    assert BATTERY_CELL_AC_IMPEDANCE_OHM == pytest.approx(0.010)
    assert not hasattr(fitted_package_module, "BATTERY_CELL_DC_RESISTANCE_OHM_REF")


def test_grounded_rint_refuses_to_invent_an_absolute_prior(tmp_path):
    with pytest.raises(ValueError, match="fixed 40 mOhm/cell prior"):
        build_grounded_rint_map(
            pd.DataFrame(),
            tmp_path / "rint.csv",
            np.asarray([0.10, 0.50, 0.95]),
            np.asarray([0.0, 25.0, 40.0]),
        )


def test_grounded_ocv_refuses_single_current_loaded_curve(tmp_path):
    with pytest.raises(ValueError, match="single-current loaded discharge curve"):
        build_grounded_ocv_curve(tmp_path / "ocv.csv")


def test_grounded_battery_maps_accept_only_a_passing_ecm_summary(tmp_path):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps({
        "gate_pass": True,
        "fixed_cell_resistance_prior_used": False,
        "loaded_voltage_slope_used_as_r0": False,
    }), encoding="utf-8")
    ocv_source = tmp_path / "ocv_source.csv"
    pd.DataFrame({
        "soc": np.linspace(0.0, 1.0, 6),
        "ocv_v": np.linspace(80.0, 108.0, 6),
    }).to_csv(ocv_source, index=False)
    r0_source = tmp_path / "r0_source.csv"
    pd.DataFrame(
        [[0.18, 0.16, 0.17], [0.14, 0.12, 0.13]],
        index=[0.0, 30.0],
        columns=[0.0, 0.5, 1.0],
    ).to_csv(r0_source)

    ocv, ocv_summary = build_grounded_ocv_curve(
        tmp_path / "ocv.csv",
        identified_ocv_csv=ocv_source,
        identification_summary_json=summary_path,
    )
    r0, r0_summary = build_grounded_rint_map(
        ocv,
        tmp_path / "r0.csv",
        np.asarray([0.0, 0.5, 1.0]),
        np.asarray([0.0, 15.0, 30.0]),
        identified_r0_csv=r0_source,
        identification_summary_json=summary_path,
    )
    assert len(ocv) == 6
    assert (r0.to_numpy(dtype=float) > 0.0).all()
    assert ocv_summary["fixed_cell_resistance_prior_used"] is False
    assert r0_summary["cell_and_wiring_decomposition_claimed"] is False


def test_identification_battery_bounds_enforce_new_pack_capacity_ceiling():
    assert BATTERY_E_NOM_MIN_WH < BATTERY_E_NOM_MAX_WH
    assert BATTERY_E_NOM_MAX_WH == pytest.approx(3011.0)
    assert 0.9 <= BATTERY_RINT_SCALE_MIN < BATTERY_RINT_SCALE_MAX <= 1.0
    assert 0.0 < BATTERY_RLINE_MIN_OHM < BATTERY_RLINE_MAX_OHM <= 0.012
    assert BATTERY_ETA_CHARGE_MIN >= 0.97


def test_apply_fit_synchronizes_headwind_and_live_aux_initial_value(tmp_path: Path):
    cfg = {
        "model": {"soc_max": 0.98, "headwind_gain": 0.99},
        "simulation": {"soc0": 0.98},
        "live": {"autocal": {"aux_power_w_init": 8.0}},
    }
    fitted = apply_fit_to_cfg(
        cfg,
        package_dir=tmp_path,
        map_assets={},
        pv=PvFitResult(0.93, 0.057, 0.0, 180.0),
        batt=BatteryFitResult(0.97, 2990.0, 2.7, 0.02, 0.92, 0.0, 2.5),
        mot=MotionFitResult(0.106, 0.0075, 21.0, 0.76, 1.04, 0.13, 0.0, 150.0, 150.0),
        observed_log_csv=tmp_path / "observed.csv",
    )
    assert fitted["model"]["headwind_gain"] == pytest.approx(0.13)
    assert fitted["live"]["autocal"]["aux_power_w_init"] == pytest.approx(21.0)


def test_terminal_anchor_uncertainty_cannot_be_tighter_than_model_floor():
    assert terminal_anchor_sigma({"soc_sigma": 0.10}, "soc_sigma", 0.02) == pytest.approx(0.10)
    assert terminal_anchor_sigma({"soc_sigma": 0.001}, "soc_sigma", 0.02) == pytest.approx(0.02)


def test_terminal_soc_consistency_gate_uses_the_complete_evidence_spread():
    failed = summarize_channels([0.33, 0.44, 0.53], max_spread=0.05)
    assert failed["high_precision_gate_pass"] is False
    assert failed["spread_percentage_points"] == pytest.approx(20.0)
    passed = summarize_channels([0.42, 0.44, 0.45], max_spread=0.05)
    assert passed["high_precision_gate_pass"] is True


def test_report_does_not_substitute_a_legacy_manifest_for_configured_run(tmp_path):
    package_dir = tmp_path / "vehicle"
    package_dir.mkdir()
    legacy = package_dir / "outputs" / "prerace" / "latest_simulation_run.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}", encoding="utf-8")

    configured = package_dir / "outputs" / "certified" / "latest_simulation_run.json"
    profile = package_dir / "profile.yaml"
    profile.write_text(
        yaml.safe_dump(
            {"simulation": {"latest_manifest_json": str(configured)}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    assert locate_fullsim_manifest(package_dir, profile) is None
    configured.parent.mkdir(parents=True)
    configured.write_text("{}", encoding="utf-8")
    assert locate_fullsim_manifest(package_dir, profile) == configured.resolve()


def test_fastest_certified_profile_keeps_full_course_and_terminal_band(tmp_path):
    source = tmp_path / "profile.yaml"
    destination = tmp_path / "profile_fastest_certified.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "meta": {"name": "vehicle"},
                "simulation": {"soc0": 0.99, "energy_budget": True},
                "model": {"soc_min": 0.1, "soc_max": 0.98},
                "mpc": {"race_km": 3026.9, "upper_cost": {"w_uncertainty_reserve": 5.0}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    out = build_fastest_certified_profile(
        source,
        destination,
        grid_levels=5,
        cert_max_evaluations=250000,
        shgo_samples=512,
        shgo_iters=4,
        max_iter=256,
    )

    assert out["mpc"]["race_km"] == pytest.approx(3026.9)
    assert out["mpc"]["soc_finish_target"] == pytest.approx(0.1)
    assert out["mpc"]["soc_finish_tol"] == pytest.approx(0.005)
    assert out["mpc"]["upper_cost"]["objective_mode"] == "fastest_feasible"
    assert out["mpc"]["upper_cost"]["w_uncertainty_reserve"] == pytest.approx(0.0)
    assert out["mpc"]["upper_global_search_mode"] == "certify"
    assert out["mpc"]["upper_cert_progress_interval"] == 25
    assert out["mpc"]["execution_soc_trajectory_guard_enabled"] is False
    assert out["mpc"]["prediction_execution_soc_tolerance"] == pytest.approx(0.005)
    assert out["simulation"]["soc0"] == pytest.approx(0.98)
    assert out["simulation"]["energy_budget"] is False
    assert destination.stem in out["simulation"]["latest_manifest_json"]
    assert destination.exists()


def build_test_model() -> SolarCarModel:
    return SolarCarModel(
        ROOT / "maps" / "drive_eff_map.csv",
        ROOT / "maps" / "regen_eff_map.csv",
        ROOT / "maps" / "Rint_T_by_soc.csv",
        params=Params(P_aux=21.0, P_aux_stopped=21.0, P_aux_night=0.0, V_min=77.0, V_max=103.0),
    )


def test_numeric_vehicle_model_runs_without_optional_casadi(monkeypatch):
    model = build_test_model()
    monkeypatch.setattr(model_module, "ca", None)

    out = model.electrical_balance(15.0, 1.0, 0.8, 25.0, 500.0, 30.0, headwind_ms=2.0)

    assert np.isfinite(float(out["P_pack"]))
    assert np.isfinite(float(out["I"]))
    assert float(out["P_pack"]) == pytest.approx(float(out["I"]) * float(out["V"]), abs=1.0e-6)


def test_identification_power_model_accounts_for_vehicle_inertia():
    model = build_test_model()
    common = (54.0, 0.0, 0.0, 0.0, model, 0.11, 0.007, 21.0, 1.0, 1.0)
    steady = motion_power_prediction(*common, acceleration_ms2=0.0)
    accelerating = motion_power_prediction(*common, acceleration_ms2=0.4)
    decelerating = motion_power_prediction(*common, acceleration_ms2=-0.4)
    assert accelerating > steady
    assert decelerating < steady


def test_identification_auxiliary_power_is_added_on_the_dc_side():
    model = build_test_model()
    common = (54.0, 0.0, 0.0, 0.0, model, 0.11, 0.007)
    with_aux = motion_power_prediction(*common, 21.0, 1.0, 1.0)
    without_aux = motion_power_prediction(*common, 0.0, 1.0, 1.0)
    assert with_aux - without_aux == pytest.approx(21.0, abs=1.0e-9)


def test_auxiliary_load_is_added_on_electrical_side_of_drivetrain():
    model = build_test_model()
    active = model.electrical_balance(15.0, 0.0, 0.8, 25.0, 0.0, 25.0)
    off = model.electrical_balance(15.0, 0.0, 0.8, 25.0, 0.0, 25.0, aux_power_w=0.0)
    assert float(active["P_pack"] - off["P_pack"]) == pytest.approx(21.0, abs=1.0e-9)
    assert float(active["P_aux"]) == pytest.approx(21.0, abs=1.0e-9)


def test_night_stopped_auxiliary_load_can_be_fully_disabled():
    model = build_test_model()
    aux = model.scheduled_auxiliary_power(is_driving=False, irradiance_wm2=0.0)
    out = model.electrical_balance(0.0, 0.0, 0.8, 25.0, 0.0, 25.0, aux_power_w=aux)
    assert float(out["P_pack"]) == pytest.approx(0.0, abs=1.0e-9)
    assert float(out["P_aux"]) == pytest.approx(0.0, abs=1.0e-9)


def test_daytime_stop_keeps_auxiliary_load_active():
    model = build_test_model()
    aux = model.scheduled_auxiliary_power(is_driving=False, irradiance_wm2=500.0)
    out = model.electrical_balance(0.0, 0.0, 0.8, 25.0, 500.0, 25.0, aux_power_w=aux)
    off = model.electrical_balance(0.0, 0.0, 0.8, 25.0, 500.0, 25.0, aux_power_w=0.0)
    assert aux == pytest.approx(21.0)
    assert float(out["P_pack"] - off["P_pack"]) == pytest.approx(21.0, abs=1.0e-9)


def test_live_aux_override_is_ignored_only_during_night_shutdown():
    model = build_test_model()
    model.aux_power_override_w = 24.5

    assert model.scheduled_auxiliary_power(is_driving=True, irradiance_wm2=0.0) == pytest.approx(24.5)
    assert model.scheduled_auxiliary_power(is_driving=False, irradiance_wm2=500.0) == pytest.approx(24.5)
    assert model.scheduled_auxiliary_power(is_driving=False, irradiance_wm2=0.0) == pytest.approx(0.0)


def test_identification_replay_soc_does_not_overwrite_operational_soc0(tmp_path):
    cfg = {"simulation": {"soc0": 0.98}, "model": {"soc_max": 0.98}}
    pv = PvFitResult(1.0, 0.03, 0.0, 0.0)
    batt = BatteryFitResult(0.8613, 3187.6, 2.5, 0.05, 0.93, 0.0, 0.0)
    mot = MotionFitResult(0.1075, 0.0076, 21.178, 0.74, 1.05, 0.12, 0.0, 0.0, 1.0)
    out = apply_fit_to_cfg(
        cfg,
        package_dir=tmp_path,
        map_assets={},
        pv=pv,
        batt=batt,
        mot=mot,
        observed_log_csv=tmp_path / "replay.csv",
    )
    assert out["simulation"]["soc0"] == pytest.approx(0.98)
    assert out["identification"]["fitted_replay_soc0"] == pytest.approx(0.8613)
    assert out["model"]["P_aux_stopped"] == pytest.approx(21.178)
    assert out["model"]["P_aux_night"] == pytest.approx(0.0)


def test_restart_soc_ignores_stale_zero_voltage_and_uses_stationary_window():
    model = build_test_model()
    ocv = pd.DataFrame({"soc": [0.1, 0.5, 0.98], "ocv_v": [80.0, 90.0, 103.0]})
    replay = pd.DataFrame(
        {
            "battery_voltage_v": [0.0, 0.0, 90.0, 90.1, 89.9, 90.0],
            "battery_current_a": [0.2, 0.2, 0.0, 0.0, 0.0, 0.0],
            "Tamb_archive_C": [25.0] * 6,
            "speed_kmh": [90.0, 3.0, 2.0, 0.0, 0.0, 0.0],
        }
    )

    soc = robust_segment_anchor_soc(replay, 0, ocv, model, 1.0, 0.0, 0.98)

    assert soc == pytest.approx(0.5, abs=0.01)
    assert model.p.soc_min <= soc <= model.p.soc_max


def test_vehicle_fit_uses_measured_pv_without_destroying_forecast_column():
    frame = pd.DataFrame(
        {
            "solar_power_w_model": [800.0, 400.0, 0.0],
            "solar_power_w_obs": [500.0, np.nan, -2.0],
        }
    )

    conditioned = condition_vehicle_fit_on_measured_pv(frame)

    np.testing.assert_allclose(conditioned["solar_power_w_forecast_model"], [800.0, 400.0, 0.0])
    np.testing.assert_allclose(conditioned["solar_power_w_model"], [500.0, 400.0, 0.0])
    assert list(conditioned["vehicle_fit_solar_source"]) == [
        "measured",
        "forecast_fallback",
        "measured",
    ]


def test_hybrid_upper_solver_auto_mode_can_skip_cem_when_seed_is_enough():
    def cost(x):
        x = np.asarray(x, dtype=float)
        return float(np.sum((x - np.array([1.0, 2.0], dtype=float)) ** 2))

    x, info = hybrid_bounded_minimize(
        cost,
        np.array([4.0, -1.0], dtype=float),
        [(-5.0, 5.0), (-5.0, 5.0)],
        maxiter=20,
        structured_seeds=[("near_opt", np.array([1.1, 1.9], dtype=float))],
        cem_enabled=True,
        cem_mode="auto",
        local_refine_topk=1,
        rng_seed=0,
    )
    np.testing.assert_allclose(x, np.array([1.0, 2.0], dtype=float), atol=1.0e-5)
    assert info["cem_used"] is False


def test_hybrid_upper_solver_always_mode_runs_cem():
    def cost(x):
        x = np.asarray(x, dtype=float)
        return float(np.sum((x - np.array([2.0, 3.0], dtype=float)) ** 2))

    x, info = hybrid_bounded_minimize(
        cost,
        np.array([-3.0, -4.0], dtype=float),
        [(-5.0, 5.0), (-5.0, 5.0)],
        maxiter=20,
        cem_enabled=True,
        cem_mode="always",
        cem_generations=2,
        cem_population=5,
        cem_elite=2,
        local_refine_topk=2,
        rng_seed=3,
    )
    np.testing.assert_allclose(x, np.array([2.0, 3.0], dtype=float), atol=1.0e-4)
    assert info["cem_used"] is True


def test_upper_solver_certifies_the_complete_finite_grid_then_runs_shgo():
    def cost(x):
        x = np.asarray(x, dtype=float)
        return float((x[0] - 0.5) ** 2 + (x[1] + 0.5) ** 2)

    x, info = hybrid_bounded_minimize(
        cost,
        np.array([0.0, 0.0], dtype=float),
        [(-1.0, 1.0), (-1.0, 1.0)],
        maxiter=30,
        cem_mode="certify",
        shgo_samples=32,
        shgo_iters=1,
        cert_grid_levels=3,
        cert_max_evaluations=9,
    )
    np.testing.assert_allclose(x, np.array([0.5, -0.5]), atol=1.0e-5)
    assert info["discrete_global_proof"] is True
    assert info["discrete_grid_candidates"] == 9
    assert info["discrete_grid_nonfinite"] == 0
    assert info["shgo_used"] is True
    assert info["continuous_global_proof"] is False


def test_finite_grid_certificate_fails_if_any_candidate_cannot_be_evaluated():
    def cost(x):
        if float(x[0]) < 0.0:
            raise ValueError("invalid model region")
        return float(x[0] ** 2)

    _, info = hybrid_bounded_minimize(
        cost,
        np.array([0.5]),
        [(-1.0, 1.0)],
        maxiter=0,
        cem_mode="certify",
        shgo_samples=4,
        shgo_iters=1,
        cert_grid_levels=3,
        cert_max_evaluations=3,
    )

    assert info["discrete_grid_candidates"] == 3
    assert info["discrete_grid_nonfinite"] == 1
    assert info["discrete_global_proof"] is False


def test_terminal_soc_cost_accepts_only_the_configured_finish_band():
    cfg = UpperCostConfig(w_soc_terminal=1.0e6, constraint_penalty=1.0e6)
    assert upper_terminal_cost(
        cfg,
        z_terminal=0.105,
        term_soc_min=0.1,
        soc_finish_target=0.1,
        soc_finish_tol=0.01,
    ) == pytest.approx(0.0)
    assert upper_terminal_cost(
        cfg,
        z_terminal=0.2,
        term_soc_min=0.1,
        soc_finish_target=0.1,
        soc_finish_tol=0.01,
    ) > 0.0
    assert upper_terminal_cost(
        cfg,
        z_terminal=0.09,
        term_soc_min=0.1,
        soc_finish_target=0.1,
        soc_finish_tol=0.01,
    ) > 0.0


def test_fastest_feasible_stage_cost_is_time_only_inside_constraints():
    cfg = UpperCostConfig(
        objective_mode="fastest_feasible",
        w_wait=1.0,
        w_travel_time=1.0,
        w_speed_smooth=1.0e9,
        w_pack_energy=1.0e9,
        constraint_penalty=1.0e8,
    )
    kwargs = dict(
        dt_wait=10.0, dt_travel=100.0, v_kmh=60.0, v_prev_kmh=10.0,
        vmax_local_kmh=100.0, drive_limits=(0.0, 100.0), dv_limit_kmhps=0.0,
        I_a=10.0, V_v=90.0, P_pv_w=500.0, P_pack_w=900.0,
        P_pack_prev_w=0.0, P_mech_wheel_w=800.0, losses_int_w=20.0,
        losses_line_w=5.0, F_aero_n=30.0, kinetic_step_wh=100.0,
        z_next=0.5, Tb_next_c=30.0, term_soc_min=0.1, soc_min=0.1,
        soc_max=0.98, temp_min_c=-20.0, temp_max_c=60.0,
        day_end_soc_min=0.1, day_end_crossing=False, soc_day_end_max=-1.0,
        soc_day_track_target=0.7, soc_day_track_tol=0.01, I_max=40.0,
        I_chg_min=-16.5, V_min=77.0, V_max=103.0, time_ahead_h=1.0,
    )
    assert upper_stage_cost(cfg, **kwargs) == pytest.approx(110.0)
    kwargs["I_a"] = 50.0
    assert upper_stage_cost(cfg, **kwargs) > 110.0


def test_self_learning_persists_the_exact_runtime_weight_precision():
    raw = {"w_speed_smooth": 240.79830998621753, "w_current_sq": 0.013423375947993556}
    assert canonical_runtime_weights(raw) == {
        "w_speed_smooth": 240.798309986,
        "w_current_sq": 0.013423375948,
    }


def test_self_learning_can_persist_validation_fidelity_overrides():
    cfg = {"mpc": {"upper_max_iter": 8}}
    set_nested_value(cfg, "mpc.reference_speed_tracking.enabled", False)
    set_nested_value(cfg, "mpc.upper_max_iter", 16)
    assert cfg["mpc"]["upper_max_iter"] == 16
    assert cfg["mpc"]["reference_speed_tracking"]["enabled"] is False


def test_apply_actual_event_annotations_sets_manifest_flags():
    df = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(
                [
                    "2025-08-25T01:40:00Z",
                    "2025-08-25T02:15:00Z",
                    "2025-08-25T03:10:00Z",
                ],
                utc=True,
            ),
            "exclude_power_fit": [False, False, False],
            "exclude_voltage_fit": [False, False, False],
            "exclude_weather_fit": [False, False, False],
            "exclude_reason": ["", "", ""],
        }
    )
    payload = {
        "events": [
            {
                "label": "day2_front_mppt_crimp_fault",
                "start_local": "2025-08-25T11:20:00",
                "end_local": "2025-08-25T11:50:00",
                "timezone": "Australia/Darwin",
                "fit_flags": {
                    "exclude_power_fit": True,
                    "exclude_voltage_fit": False,
                    "exclude_weather_fit": True,
                },
            }
        ]
    }
    out = apply_actual_event_annotations(df, payload)
    assert bool(out.loc[0, "exclude_power_fit"]) is False
    assert bool(out.loc[1, "exclude_power_fit"]) is True
    assert bool(out.loc[1, "exclude_weather_fit"]) is True
    assert "day2_front_mppt_crimp_fault" in out.loc[1, "exclude_reason"]
    assert bool(out.loc[2, "exclude_power_fit"]) is False
