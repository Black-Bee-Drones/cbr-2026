from __future__ import annotations

import math

from mapping_v2.custom_types import XY, XYZ
from nectar.control.vehicle.drone import VehicleDrone


def enu_to_takeoff(
    x: float,
    y: float,
    takeoff_x: float,
    takeoff_y: float,
    takeoff_yaw: float,
) -> XY:
    dx = x - takeoff_x
    dy = y - takeoff_y
    c = math.cos(takeoff_yaw)
    s = math.sin(takeoff_yaw)
    return (dx * c + dy * s, -dx * s + dy * c)


def drone_xy_takeoff(
    drone: VehicleDrone,
    takeoff_xyz: XYZ,
    takeoff_yaw: float,
) -> XY:
    p = drone.position.position
    return enu_to_takeoff(p.x, p.y, takeoff_xyz[0], takeoff_xyz[1], takeoff_yaw)
