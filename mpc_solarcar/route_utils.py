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


def average_profile(route_df, s0_km, s1_km, field: str, default: float = 0.0) -> float:
    """Return the distance average of a piecewise-linear profile field.

    A coarse prediction segment must preserve the integrated road load rather
    than sample a potentially noisy 100 m grade at one endpoint. Values beyond
    the table are held at the nearest endpoint, matching ``interpolate_profile``.
    """
    start = float(s0_km)
    end = float(s1_km)
    if not np.isfinite(start) or not np.isfinite(end):
        return float(default)
    if end < start:
        start, end = end, start
    return float(
        average_profile_segments(
            route_df,
            np.asarray([start], dtype=float),
            np.asarray([end - start], dtype=float),
            field,
            default,
        )[0]
    )


def average_profile_segments(route_df, starts_km, lengths_km, field: str, default: float = 0.0):
    """Vector wrapper for prediction meshes with nonuniform segment lengths."""
    starts = np.asarray(starts_km, dtype=float)
    lengths = np.asarray(lengths_km, dtype=float)
    if starts.shape != lengths.shape:
        raise ValueError('starts_km and lengths_km must have identical shapes')
    if field not in route_df.columns:
        return np.full(starts.shape, float(default), dtype=float)

    distance = pd.to_numeric(route_df['dist_km'], errors='coerce').to_numpy(dtype=float)
    values = pd.to_numeric(route_df[field], errors='coerce').to_numpy(dtype=float)
    finite = np.isfinite(distance) & np.isfinite(values)
    if int(finite.sum()) < 2:
        return np.full(starts.shape, float(default), dtype=float)
    order = np.argsort(distance[finite], kind='stable')
    distance = distance[finite][order]
    values = values[finite][order]
    distance, unique_index = np.unique(distance, return_index=True)
    values = values[unique_index]
    if len(distance) < 2:
        return np.full(starts.shape, float(default), dtype=float)

    dx = np.diff(distance)
    segment_slope = np.diff(values) / dx
    cumulative = np.concatenate(
        ([0.0], np.cumsum(0.5 * (values[:-1] + values[1:]) * dx))
    )

    def antiderivative(query):
        query = np.asarray(query, dtype=float)
        result = np.empty_like(query)
        below = query <= distance[0]
        above = query >= distance[-1]
        inside = ~(below | above)
        result[below] = (query[below] - distance[0]) * values[0]
        result[above] = cumulative[-1] + (query[above] - distance[-1]) * values[-1]
        if np.any(inside):
            index = np.searchsorted(distance, query[inside], side='right') - 1
            index = np.clip(index, 0, len(distance) - 2)
            local_dx = query[inside] - distance[index]
            result[inside] = (
                cumulative[index]
                + values[index] * local_dx
                + 0.5 * segment_slope[index] * np.square(local_dx)
            )
        return result

    flat_starts = starts.ravel()
    flat_lengths = np.maximum(0.0, lengths.ravel())
    flat_ends = flat_starts + flat_lengths
    integral = antiderivative(flat_ends) - antiderivative(flat_starts)
    result = np.empty_like(flat_starts)
    positive = flat_lengths > 1.0e-12
    result[positive] = integral[positive] / flat_lengths[positive]
    result[~positive] = np.interp(
        flat_starts[~positive], distance, values, left=values[0], right=values[-1]
    )
    return result.reshape(starts.shape)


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
