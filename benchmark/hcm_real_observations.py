"""Shared checks for observed segment identity and usable traffic targets."""
from __future__ import annotations

import math


def geometry_distance_km(lat: float, lon: float, flow: dict) -> float:
    """Distance to the polyline, using a local metric projection around the anchor.

    Measuring only vertices overestimates distance on sparsely sampled roads.
    This local approximation is appropriate for the sub-km acceptance threshold.
    """
    points = flow.get("coordinates", {}).get("coordinate", [])
    if not points:
        raise ValueError("missing_segment_geometry")
    xy = []
    for point in points:
        p_lat, p_lon = float(point["latitude"]), float(point["longitude"])
        if not (math.isfinite(p_lat) and math.isfinite(p_lon)
                and -90 <= p_lat <= 90 and -180 <= p_lon <= 180):
            raise ValueError("invalid_segment_geometry")
        xy.append(((p_lon - lon) * 111.195 * math.cos(math.radians(lat)),
                   (p_lat - lat) * 111.195))
    best = min(math.hypot(x, y) for x, y in xy)
    for (ax, ay), (bx, by) in zip(xy, xy[1:]):
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        t = max(0., min(1., -(ax * dx + ay * dy) / length)) if length else 0.
        best = min(best, math.hypot(ax + t * dx, ay + t * dy))
    return best


def validate_flow(segment: dict, flow: dict, max_distance_km: float = 0.5) -> float:
    """Reject wrong identity/malformed observations; closures remain valid states."""
    if not isinstance(flow, dict) or not flow.get("openlr"):
        raise ValueError("missing_openlr")
    expected = segment.get("approved_openlr")
    if expected and flow["openlr"] != expected:
        raise ValueError("segment_identity_mismatch")
    distance = geometry_distance_km(float(segment["lat"]), float(segment["lon"]), flow)
    if distance > max_distance_km:
        raise ValueError("segment_too_far_from_anchor")
    if not isinstance(flow.get("roadClosure"), bool):
        raise ValueError("invalid_road_closure")
    if flow["roadClosure"]:
        return distance
    for key in ("currentSpeed", "freeFlowSpeed", "currentTravelTime", "freeFlowTravelTime", "confidence"):
        value = flow.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("invalid_traffic_metrics")
        if (key == "confidence" and not 0 <= value <= 1) or (key != "confidence" and value <= 0):
            raise ValueError("invalid_traffic_metrics")
    return distance
