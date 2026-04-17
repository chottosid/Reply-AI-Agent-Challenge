"""Geospatial tools for location-based fraud detection."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from geopy.distance import geodesic


def interpolate_position(
    pings: list,
    target_time: datetime,
) -> Optional[tuple[float, float]]:
    """Linearly interpolate user position at target_time from GPS pings.

    Pings must be sorted by timestamp.
    Returns (lat, lng) or None if no bracketing pings found.
    """
    if not pings:
        return None

    # Find bracketing pings
    before = None
    after = None
    for ping in pings:
        if ping.timestamp <= target_time:
            before = ping
        elif ping.timestamp > target_time and after is None:
            after = ping
            break

    if before is None and after is None:
        return None

    if before is None:
        return (after.lat, after.lng)

    if after is None:
        return (before.lat, before.lng)

    # Linear interpolation
    total_seconds = (after.timestamp - before.timestamp).total_seconds()
    if total_seconds == 0:
        return (before.lat, before.lng)

    fraction = (target_time - before.timestamp).total_seconds() / total_seconds
    fraction = max(0.0, min(1.0, fraction))

    lat = before.lat + (after.lat - before.lat) * fraction
    lng = before.lng + (after.lng - before.lng) * fraction
    return (lat, lng)


def compute_distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute distance in km between two lat/lng points using geodesic distance."""
    return geodesic((lat1, lng1), (lat2, lng2)).km


def detect_impossible_travel(
    pings: list,
    max_speed_kmh: float = 1000.0,
) -> list[tuple]:
    """Detect impossible travel between consecutive GPS pings.

    Returns list of (ping_before, ping_after, implied_speed_kmh) tuples.
    """
    impossible = []
    for i in range(1, len(pings)):
        prev = pings[i - 1]
        curr = pings[i]

        time_hours = (curr.timestamp - prev.timestamp).total_seconds() / 3600
        if time_hours <= 0:
            continue

        distance_km = compute_distance_km(prev.lat, prev.lng, curr.lat, curr.lng)
        speed_kmh = distance_km / time_hours

        if speed_kmh > max_speed_kmh:
            impossible.append((prev, curr, speed_kmh))

    return impossible


def score_location_consistency(
    distance_km: float,
    trusted_km: float = 5.0,
    suspicious_km: float = 50.0,
    very_suspicious_km: float = 200.0,
) -> float:
    """Convert a distance in km to a geo-anomaly score.

    Returns 0.0 (consistent) to 1.0 (very suspicious).
    """
    if distance_km <= trusted_km:
        return 0.0
    elif distance_km <= suspicious_km:
        return 0.3 * (distance_km - trusted_km) / (suspicious_km - trusted_km)
    elif distance_km <= very_suspicious_km:
        return 0.3 + 0.3 * (distance_km - suspicious_km) / (very_suspicious_km - suspicious_km)
    else:
        return min(0.6 + 0.1 * min(distance_km / very_suspicious_km, 4.0), 1.0)
