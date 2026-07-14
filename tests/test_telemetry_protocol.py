from datetime import datetime, timezone

import pytest

from mpc_solarcar.telemetry_protocol import parse_source_timestamp, validate_source_timestamp


def test_parse_source_timestamp_accepts_utc_iso_and_unix():
    expected = datetime(2027, 8, 28, 1, 23, 45, tzinfo=timezone.utc).timestamp()
    assert parse_source_timestamp({"timestamp_utc": "2027-08-28T01:23:45Z"}) == pytest.approx(expected)
    assert parse_source_timestamp({"ts_unix": expected}) == pytest.approx(expected)
    assert parse_source_timestamp({"timestamp_utc": "2027-08-28T01:23:45"}) is None


def _validate(payload, *, now=100.0, last=None):
    return validate_source_timestamp(
        payload,
        now_unix=now,
        last_source_unix=last,
        required=True,
        max_age_sec=5.0,
        max_future_skew_sec=2.0,
        max_out_of_order_sec=0.0,
    )


def test_timestamp_validation_rejects_stale_future_missing_and_replay():
    assert _validate({"ts_unix": 99.0}).accepted
    assert _validate({"ts_unix": 90.0}).reason == "stale_packet"
    assert _validate({"ts_unix": 103.0}).reason == "future_packet"
    assert _validate({}).reason == "missing_or_invalid_timestamp"
    assert _validate({"ts_unix": 99.0}, last=99.0).reason == "duplicate_packet"
    assert _validate({"ts_unix": 98.9}, last=99.0).reason == "out_of_order_packet"


def test_timestamp_can_be_optional_for_controlled_legacy_tests():
    result = validate_source_timestamp(
        {},
        now_unix=100.0,
        last_source_unix=None,
        required=False,
        max_age_sec=5.0,
        max_future_skew_sec=2.0,
        max_out_of_order_sec=0.0,
    )
    assert result.accepted
