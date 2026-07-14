import numpy as np
import pandas as pd
import math


def _interp_field(d, y, s_km, default=0.0):
    if len(d) < 2:
        return float(default)
    s = np.clip(s_km, d[0], d[-1])
    i = np.searchsorted(d, s) - 1
    i = np.clip(i, 0, len(d) - 2)
    t = 0.0 if d[i + 1] == d[i] else (s - d[i]) / (d[i + 1] - d[i])
    return float((1 - t) * y[i] + t * y[i + 1])


def interpolate_route(route_df, s_km):
    d = route_df['dist_km'].values
    lat = route_df['lat'].values
    lon = route_df['lon'].values
    latp = _interp_field(d, lat, s_km, default=float(lat[0]) if len(lat) else 0.0)
    lonp = _interp_field(d, lon, s_km, default=float(lon[0]) if len(lon) else 0.0)
    return latp, lonp


def interpolate_route_with_alt(route_df, s_km):
    lat, lon = interpolate_route(route_df, s_km)
    alt = None
    for col in ('alt_m', 'altitude_m', 'elev_m'):
        if col in route_df.columns:
            d = route_df['dist_km'].values
            alt = _interp_field(d, route_df[col].values, s_km, default=float(route_df[col].values[0]))
            break
    return lat, lon, alt


def interpolate_profile(route_df, s_km, field: str, default: float = 0.0) -> float:
    if field not in route_df.columns:
        return float(default)
    d = route_df['dist_km'].values
    return _interp_field(d, route_df[field].values, s_km, default=default)


def interpolate_route_heading(route_df, s_km, span_km: float = 0.5) -> float:
    if len(route_df) < 2:
        return 0.0
    s0 = float(s_km) - float(span_km)
    s1 = float(s_km) + float(span_km)
    lat0, lon0 = interpolate_route(route_df, s0)
    lat1, lon1 = interpolate_route(route_df, s1)
    lat0r = math.radians(float(lat0))
    lat1r = math.radians(float(lat1))
    dlon = math.radians(float(lon1) - float(lon0))
    y = math.sin(dlon) * math.cos(lat1r)
    x = math.cos(lat0r) * math.sin(lat1r) - math.sin(lat0r) * math.cos(lat1r) * math.cos(dlon)
    return float((math.degrees(math.atan2(y, x)) + 360.0) % 360.0)
