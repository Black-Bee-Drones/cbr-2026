"""Conversions between the vision (ENU) frame, the takeoff frame and the body frame.

Ported from mapping_v2/utils/frames.py. All rotations live here so the sign
conventions are written down once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from nectar.control import MoveReference
from nectar.control.vehicle.target_computer import TargetComputer
from nectar.control.vehicle.types import LocalPose, LocalTarget, Vec3

if TYPE_CHECKING:
    from nectar.control.vehicle.drone import VehicleDrone

XY = tuple[float, float]


@dataclass(frozen=True)
class TakeoffPose:
    """Drone pose in the takeoff frame (x forward, y left, z up, yaw CCW rad)."""

    x: float
    y: float
    z: float
    yaw: float

    @property
    def xy(self) -> XY:
        return (self.x, self.y)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def rotate(x: float, y: float, angle: float) -> XY:
    """Rotate (x, y) counter-clockwise by `angle`."""
    c, s = math.cos(angle), math.sin(angle)
    return (c * x - s * y, s * x + c * y)


def clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def takeoff_to_body(x: float, y: float, pose: TakeoffPose) -> XY:
    """Takeoff-frame vector -> body-frame (forward, left) vector."""
    return rotate(x, y, -pose.yaw)


def home_from_drone(drone: VehicleDrone) -> Optional[LocalTarget]:
    """Current vision pose as the takeoff reference (vision z, not lidar)."""
    pose = drone.position
    if pose is None or not hasattr(pose, "position") or not isinstance(pose, LocalPose):
        return None
    return LocalTarget(
        position=Vec3(pose.position.x, pose.position.y, pose.position.z),
        yaw=pose.yaw,
    )


def current_pose(drone: VehicleDrone, home: LocalTarget) -> Optional[TakeoffPose]:
    """Vision pose of the drone expressed in the takeoff frame."""
    pose = drone.position
    if pose is None or not hasattr(pose, "position") or not isinstance(pose, LocalPose):
        return None
    tx, ty = rotate(
        pose.position.x - home.position.x, pose.position.y - home.position.y, -home.yaw
    )
    return TakeoffPose(
        tx, ty, pose.position.z - home.position.z, wrap_angle(pose.yaw - home.yaw)
    )


def takeoff_target(
    x: float, y: float, z: float, yaw_deg: float, home: LocalTarget
) -> LocalTarget:
    """Takeoff-frame point and heading (degrees, CCW) -> ENU LocalTarget.

    Same math as move_to(..., reference=MoveReference.TAKEOFF).
    """
    return TargetComputer.compute_local_target(
        current_pos=home.position,
        current_yaw=home.yaw,
        x=x,
        y=y,
        z=z,
        yaw=yaw_deg,
        reference=MoveReference.TAKEOFF,
        takeoff_pos=home,
    )
