"""Where to stop in front of the operator. Takeoff frame: x forward, y left, yaw CCW."""
from __future__ import annotations

import math


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def world_to_takeoff(
    x: float, y: float, home_x: float, home_y: float, home_yaw: float
) -> tuple[float, float]:
    """ENU point -> takeoff frame (origin and heading of home)."""
    dx, dy = x - home_x, y - home_y
    c, s = math.cos(-home_yaw), math.sin(-home_yaw)
    return (c * dx - s * dy, s * dx + c * dy)


def standoff_target(
    operator_x: float, operator_y: float, standoff: float, camera_facing: str
) -> tuple[float, float, float]:
    """(x, y, yaw_deg) to look at the operator from ``standoff`` metres.

    The point lies on the line from the takeoff pad to the operator, so the
    drone flies straight there. The yaw points the camera at the operator:
    the nose for a front camera, the tail for a back camera. Yaw is relative
    to the takeoff heading, in degrees, as ``move_to(reference=TAKEOFF)``
    expects.
    """
    if camera_facing not in ("front", "back"):
        raise ValueError(f"camera_facing must be 'front' or 'back', got {camera_facing!r}")
    dist = math.hypot(operator_x, operator_y)
    if dist < 1e-6:
        raise ValueError("operator position coincides with the takeoff pad")

    bearing = math.atan2(operator_y, operator_x)  # takeoff pad -> operator
    travel = max(0.0, dist - standoff)
    x, y = travel * math.cos(bearing), travel * math.sin(bearing)
    yaw = bearing if camera_facing == "front" else wrap_angle(bearing + math.pi)
    return x, y, math.degrees(yaw)
