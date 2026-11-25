"""Lane following with nectar's navigation PID, except for a fixed body vx.

Ported from mapping_v2/utils/lane_tracker.py. Z is always taken from the vision
pose: over the Phase 4 roof the lidar reads 1 m less and would make the drone climb.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from nectar.control import PIDController
from nectar.control.vehicle.navigator import YAW_THRESHOLD
from nectar.control.vehicle.types import LocalPose
from nectar.utils.position_utils import PositionUtils

if TYPE_CHECKING:
    from nectar.control.pid.config import PositionPIDConfig
    from nectar.control.vehicle.drone import VehicleDrone
    from nectar.control.vehicle.types import LocalTarget

Command = tuple[float, float, float, float]
Distance = tuple[float, float, float]


def _nectar_pid(gains: Optional[PositionPIDConfig], axis: str) -> PIDController:
    """Same PID as VehicleNavigator._create_pid builds for `axis`."""
    cfg = getattr(gains, axis, None)
    if cfg is None:
        return PIDController(kp=0.5, ki=0.1, output_limits=(-0.2, 0.2))
    return PIDController(
        kp=cfg.kp,
        ki=cfg.ki,
        kd=cfg.kd,
        output_limits=cfg.get_output_limits(),
        integral_limits=cfg.get_integral_limits(),
    )


def lane_body_axis(lane_dir_x: float, lane_dir_y: float, yaw_deg: float) -> str:
    """Body axis ("x" or "y") closest to a takeoff-frame lane direction when
    the drone holds takeoff-frame heading `yaw_deg` (CCW)."""
    yaw = math.radians(yaw_deg)
    c, s = math.cos(-yaw), math.sin(-yaw)
    bx = c * lane_dir_x - s * lane_dir_y
    by = s * lane_dir_x + c * lane_dir_y
    return "x" if abs(bx) >= abs(by) else "y"


class LaneTracker:
    """One iteration of nectar's VehicleNavigator.navigate_pid per step().

    Y, Z and yaw use the same gains (drone.pid_config), the same errors
    (PositionUtils.get_body_distance / compute_yaw_error), the same
    pid.update(-err) and the same dead zone (tolerance / 2). With
    fixed_axis="x" (or "y") that body velocity is replaced by ±speed towards
    the target; pick the body axis the lane runs along (see lane_body_axis).
    """

    def __init__(self, drone: VehicleDrone, speed: float, tolerance: float) -> None:
        self._drone = drone
        self._speed = speed
        self._tolerance = tolerance
        self._pids = {
            axis: _nectar_pid(drone.pid_config, axis) for axis in ("x", "y", "z", "yaw")
        }

    def reset(self) -> None:
        for pid in self._pids.values():
            pid.reset()

    def step(
        self, target: LocalTarget, fixed_axis: Optional[str] = None
    ) -> Optional[tuple[Command, Distance]]:
        """Returns ((vx, vy, vz, vyaw), (dx, dy, dz)) in body FLU, or None without pose."""
        current = self._drone.position
        if (
            current is None
            or not hasattr(current, "position")
            or not isinstance(current, LocalPose)
        ):
            return None

        dx, dy, dz = PositionUtils.get_body_distance(target, current)
        dyaw = PositionUtils.compute_yaw_error(target.yaw, current.yaw, YAW_THRESHOLD)

        dead_zone = self._tolerance / 2

        def pid(axis: str, err: float) -> float:
            v = self._pids[axis].update(-err)
            return 0.0 if abs(err) < dead_zone else v

        vx = math.copysign(self._speed, dx) if fixed_axis == "x" else pid("x", dx)
        vy = math.copysign(self._speed, dy) if fixed_axis == "y" else pid("y", dy)
        vz = pid("z", dz)
        vyaw = self._pids["yaw"].update(-dyaw)
        return (vx, vy, vz, vyaw), (dx, dy, dz)
