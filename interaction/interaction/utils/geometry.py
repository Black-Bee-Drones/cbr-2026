"""Frame helpers. Takeoff frame: x forward, y left, yaw CCW (same as mapping_v2)."""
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
