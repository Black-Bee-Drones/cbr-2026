"""Helpers shared by the states."""

from __future__ import annotations

from typing import Any

from nectar.control.vehicle.drone import VehicleDrone
from nectar.control.vehicle.types import LocalTarget
from yasmin import YASMIN_LOG_INFO, Blackboard


def bb_get(blackboard: Blackboard, key: str, default: Any = None) -> Any:
    """blackboard.get that tolerates a missing key."""
    try:
        return blackboard.get(key)
    except Exception:
        return default


def hold(drone: VehicleDrone) -> None:
    """Zero velocity in every axis."""
    drone.move_velocity(0.0, 0.0, 0.0, 0.0)


def retakeoff(
    drone: VehicleDrone,
    height: float,
    max_retries: int,
    home: LocalTarget,
    timeout: float,
) -> bool:
    """Take off from a base and keep the FIRST takeoff as the reference frame.

    ArduPilot reads the NAV_TAKEOFF altitude as absolute (above the rangefinder
    ground, or above home without one) and rejects it unless it is above the
    current reading. Sitting on the 1 m roof, a bare `height` of 1.0 is
    rejected, so the command is current altitude + `height`. nectar compares
    the climb against start + command, so it may not "settle" and returns once
    lifted after `timeout`; adjust_altitude is off because it would move_to
    yaw=0 and the next state sets its own altitude anyway.

    nectar's takeoff() re-stamps the takeoff position at the current spot, so
    the home pose is restored afterwards (as mapping_v2 does). This keeps
    MoveReference.TAKEOFF and rtl() on the real pad.
    """
    start = drone.get_altitude() or 0.0
    command = max(start, 0.0) + height
    YASMIN_LOG_INFO(f"Re-takeoff: altitude now {start:.2f} m, commanding {command:.2f} m")
    ok = drone.takeoff(
        command, max_retries=max_retries, adjust_altitude=False, timeout=timeout
    )
    if ok:
        hold(drone)
    drone.set_takeoff_position(home)
    YASMIN_LOG_INFO(f"Re-takeoff {'ok' if ok else 'FAILED'}, reference restored to home")
    return ok
