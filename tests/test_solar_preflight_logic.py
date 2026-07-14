from mpc_solarcar.solar_preflight_logic import evaluate_freshness


def test_preflight_waits_during_startup_grace():
    result = evaluate_freshness(
        elapsed_sec=2.0,
        ages_sec={},
        required=("speed",),
        timeout_sec=3.0,
        startup_grace_sec=10.0,
    )
    assert result.state == "STARTING"


def test_preflight_reports_missing_and_stale_inputs():
    missing = evaluate_freshness(
        elapsed_sec=11.0,
        ages_sec={"speed": 0.1},
        required=("speed", "distance"),
        timeout_sec=3.0,
        startup_grace_sec=10.0,
    )
    assert missing.state == "DEGRADED"
    assert "distance" in missing.diagnostic

    stale = evaluate_freshness(
        elapsed_sec=11.0,
        ages_sec={"speed": 3.1},
        required=("speed",),
        timeout_sec=3.0,
        startup_grace_sec=10.0,
    )
    assert stale.state == "DEGRADED"
    assert "stale" in stale.diagnostic


def test_preflight_runs_only_when_all_required_inputs_are_fresh():
    result = evaluate_freshness(
        elapsed_sec=11.0,
        ages_sec={"speed": 0.2, "distance": 0.4, "planner": 0.8},
        required=("speed", "distance", "planner"),
        timeout_sec=3.0,
        startup_grace_sec=10.0,
    )
    assert result.state == "RUNNING"
    assert result.health == 1.0
