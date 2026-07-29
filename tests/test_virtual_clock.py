from datetime import datetime, timedelta, timezone

from mpc_solarcar.virtual_clock import VirtualUtcClock, format_utc, parse_utc


def test_parse_utc_requires_timezone_and_normalizes_to_utc():
    assert parse_utc("2025-08-24T08:30:00+09:30").astimezone(timezone.utc).isoformat() == "2025-08-23T23:00:00+00:00"
    try:
        parse_utc("2025-08-24T08:30:00")
    except ValueError:
        pass
    else:
        raise AssertionError("timezone-free virtual time must be rejected")


def test_virtual_clock_is_opt_in_and_tracks_recorded_year():
    clock = VirtualUtcClock(max_extrapolation_sec=0.0)
    assert not clock.active
    assert clock.update("2025-08-23T22:51:20Z")
    assert clock.active
    assert clock.now().isoformat() == "2025-08-23T22:51:20+00:00"
    assert not clock.update("invalid")
    assert clock.now().year == 2025


def test_format_utc_is_fixed_microsecond_zulu():
    value = datetime(
        2025,
        8,
        24,
        8,
        21,
        20,
        123456,
        tzinfo=timezone(timedelta(hours=9, minutes=30)),
    )
    encoded = format_utc(value)
    assert encoded == "2025-08-23T22:51:20.123456Z"
    assert parse_utc(encoded) == value.astimezone(timezone.utc)
