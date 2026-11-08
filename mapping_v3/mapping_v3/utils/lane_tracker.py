"""Lane following with nectar's navigation PID, except for a fixed body vx."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from nectar.control import PIDController
from nectar.control.vehicle.navigator import YAW_THRESHOLD
from nectar.utils.position_utils import PositionUtils

from mapping_v3.config import Config

if TYPE_CHECKING:
    from nectar.control.pid.config import PositionPIDConfig
    from nectar.control.vehicle.drone import VehicleDrone
    from nectar.control.vehicle.types import LocalTarget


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


class LaneTracker:
    """One iteration of nectar's VehicleNavigator.navigate_pid per step().

    Y, Z and yaw use the same gains (drone.pid_config), the same errors
    (PositionUtils.get_body_distance / compute_yaw_error), the same
    pid.update(-err) and the same dead zone (precision / 2). With
    fixed_x=True the body vx is replaced by ±search_speed towards the target.
    """

    def __init__(self, drone: VehicleDrone, cfg: Config) -> None:
        self._drone = drone
        self._cfg = cfg
        self._pids = {
            axis: _nectar_pid(drone.pid_config, axis) for axis in ("x", "y", "z", "yaw")
        }

    def reset(self) -> None:
        for pid in self._pids.values():
            pid.reset()

    def step(
        self, target: LocalTarget, alt: Optional[float], fixed_x: bool
    ) -> Optional[tuple[tuple[float, float, float, float], tuple[float, float, float]]]:
        """Returns ((vx, vy, vz, vyaw), (dx, dy, dz)) in body FLU, or None without pose."""
        current = self._drone.position
        if current is None or not hasattr(current, "position"):
            return None

        dx, dy, dz = PositionUtils.get_body_distance(target, current)
        if alt is not None:  # as navigate_pid with altitude_source=LIDAR
            dz = self._cfg.search_alt - alt
        dyaw = PositionUtils.compute_yaw_error(target.yaw, current.yaw, YAW_THRESHOLD)

        dead_zone = self._cfg.waypoint_tolerance / 2

        def pid(axis: str, err: float) -> float:
            v = self._pids[axis].update(-err)
            return 0.0 if abs(err) < dead_zone else v

        vx = math.copysign(self._cfg.search_speed, dx) if fixed_x else pid("x", dx)
        vy = pid("y", dy)
        vz = pid("z", dz)
        vyaw = self._pids["yaw"].update(-dyaw)
        return (vx, vy, vz, vyaw), (dx, dy, dz)