from mpc_solarcar.solar_autocal_logic import daytime_stationary_aux_estimate


def test_daytime_stationary_aux_uses_pack_plus_pv():
    estimate = daytime_stationary_aux_estimate(
        ghi_wm2=700.0,
        day_ghi_threshold_wm2=150.0,
        speed_kmh=0.2,
        stationary_speed_kmh=2.0,
        pack_power_w=-378.8,
        solar_power_w=400.0,
    )
    assert estimate is not None
    assert abs(estimate - 21.2) < 1.0e-9


def test_night_or_driving_samples_do_not_recalibrate_daytime_aux():
    common = {
        "day_ghi_threshold_wm2": 150.0,
        "stationary_speed_kmh": 2.0,
        "pack_power_w": 0.0,
        "solar_power_w": 0.0,
    }
    assert daytime_stationary_aux_estimate(ghi_wm2=0.0, speed_kmh=0.0, **common) is None
    assert daytime_stationary_aux_estimate(ghi_wm2=700.0, speed_kmh=50.0, **common) is None
