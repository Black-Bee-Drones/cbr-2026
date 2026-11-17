"""Lane following with nectar's navigation PID, except for a fixed body vx."""

from __future__ import annotations

import math
import time
import yasmin
from typing import TYPE_CHECKING, Optional

from nectar.control import AltitudeSource, PIDController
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


class GroundReference:
    """LiDAR filter for step function."""

    def __init__(self, cfg: Config) -> None:
        self.offset: Optional[float] = None  # vision_z - real_alt
        self.gate: float = cfg.lidar_filter  # reject if |lidar - expected| >= gate
        self.max_rate: float = cfg.lidar_offset_rate  # m/s
        self._t: Optional[float] = None
        self.last: dict = {}

    def update(
        self, lidar: Optional[float], vision_z: Optional[float]
    ) -> Optional[float]:
        now = time.monotonic()
        dt = 0.0 if self._t is None else min(now - self._t, 0.2)
        self._t = now
        
        if lidar is not None and not (math.isfinite(lidar) and lidar > 0.05):
            lidar = None
        if vision_z is not None and not math.isfinite(vision_z):
            vision_z = None
            
        expected = accepted = h = None
        
        if vision_z is not None:
            if self.offset is None:
                if lidar is not None:
                    self.offset = vision_z - lidar
                    accepted = True
            else:
                expected = vision_z - self.offset
                if lidar is not None and abs(lidar - expected) < self.gate:
                    accepted = True
                    step = self.max_rate * dt
                    err = (vision_z - lidar) - self.offset
                    self.offset += max(-step, min(step, err))
                else:
                    accepted = False
            if self.offset is not None:
                h = vision_z - self.offset

        self.last = dict(
            lidar=lidar, vision=vision_z, expected=expected,
            offset=self.offset, h=h, accepted=accepted,
        )
        
        return h


class LaneTracker:
    """One iteration of nectar's VehicleNavigator.navigate_pid per step().

    Y, Z and yaw use the same gains (drone.pid_config), the same errors
    (PositionUtils.get_body_distance / compute_yaw_error), the same
    pid.update(-err) and the same dead zone (precision / 2). With
    fixed_x=True the body vx is replaced by ±search_speed towards the target.
    """

    def __init__(
        self, drone: VehicleDrone, cfg: Config, ground: GroundReference
    ) -> None:
        self._drone = drone
        self._cfg = cfg
        self._ground = ground
        self._pids = {
            axis: _nectar_pid(drone.pid_config, axis) for axis in ("x", "y", "z", "yaw")
        }
        self._last_log = 0.0
        self._rej_t: Optional[float] = None

    def reset(self) -> None:
        for pid in self._pids.values():
            pid.reset()
        self._rej_t = None

    def step(
        self, target: LocalTarget, alt: Optional[float], fixed_x: bool
    ) -> Optional[tuple[tuple[float, float, float, float], tuple[float, float, float]]]:
        """Returns ((vx, vy, vz, vyaw), (dx, dy, dz)) in body FLU, or None without pose."""
        current = self._drone.position
        if current is None or not hasattr(current, "position"):
            return None

        dx, dy, dz = PositionUtils.get_body_distance(target, current)
        vision = self._drone.get_altitude(AltitudeSource.VISION)
        h = self._ground.update(
            alt,
            vision,
        )
        now = time.monotonic()
        if now - self._last_log > 0.5:
            self._last_log = now
            g = self._ground.last

            def f(x):
                return "None" if x is None else f"{x:.3f}"

            yasmin.YASMIN_LOG_INFO(
                f"GR lidar={f(g['lidar'])} vis={f(g['vision'])} "
                f"exp={f(g['expected'])} off={f(g['offset'])} "
                f"h={f(g['h'])} ok={g['accepted']}"
            )
            
        if h is not None:  # filter aplied if necessary
            dz = self._cfg.search_alt - h
        dyaw = PositionUtils.compute_yaw_error(target.yaw, current.yaw, YAW_THRESHOLD)

        dead_zone = self._cfg.waypoint_tolerance / 2

        def pid(axis: str, err: float) -> float:
            v = self._pids[axis].update(-err)
            return 0.0 if abs(err) < dead_zone else v

        vx = math.copysign(self._cfg.search_speed, dx) if fixed_x else pid("x", dx)
        vy = pid("y", dy)
        vz = pid("z", dz)
        if self._ground.last.get("accepted") is False:
            if self._rej_t is None:
                self._rej_t = now
            if now - self._rej_t < self._cfg.lidar_hold_max:
                vz = 0.0  # above base: dont go for search_alt
        else:
            self._rej_t = None
        vyaw = self._pids["yaw"].update(-dyaw)

        yasmin.YASMIN_LOG_INFO(
            f"GR dz={dz} vz={vz} "
        )

        return (vx, vy, vz, vyaw), (dx, dy, dz)

