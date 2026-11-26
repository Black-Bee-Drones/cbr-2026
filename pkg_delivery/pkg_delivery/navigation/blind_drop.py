"""Vision-free delivery: descend over the configured base on the lidar alone.

The carried package may block the down camera, so the cross servo of
approach_and_land may never see the base. With Config.blind_drop (--blind-drop),
DELIVER_PACKAGE keeps the configured base position (reached with a plain
move_to), descends over it on the downward lidar and opens the gripper while
hovering at `blind_drop_altitude`.
"""

from __future__ import annotations

import math
import time
from typing import Optional

from nectar.control import AltitudeSource
from nectar.control.vehicle.drone import VehicleDrone
from nectar.control.vehicle.types import LocalTarget
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN

from pkg_delivery.config import Config
from pkg_delivery.navigation.approach import _make_pid
from pkg_delivery.navigation.common import hold
from pkg_delivery.navigation.frames import (
    clamp,
    current_pose,
    takeoff_to_body,
    wrap_angle,
)

Point3D = tuple[float, float, float]

_LOOP_PERIOD = 0.05  # s


def blind_descend(
    drone: VehicleDrone, cfg: Config, home: LocalTarget, base: Point3D
) -> bool:
    """Descend over `base` (takeoff frame) until the lidar reads blind_drop_altitude.

    The horizontal position is held on the base with the vision pose (the VSLAM
    camera is not the blocked one) and Config.deliver_yaw_deg is held. The drone
    only descends while within blind_drop_xy_tolerance of the base, so the
    lidar reading is taken over the base surface and not the floor next to it.
    Returns True hovering at the drop altitude.
    """
    tag = "[BLIND DROP]"
    pid_forward, pid_left = _make_pid(cfg), _make_pid(cfg)
    deliver_yaw = math.radians(cfg.deliver_yaw_deg)
    start = last_ok = last_log = time.monotonic()

    try:
        while time.monotonic() - start < cfg.blind_drop_timeout:
            now = time.monotonic()
            pose = current_pose(drone, home)
            height: Optional[float] = drone.get_altitude(source=AltitudeSource.LIDAR)
            if (
                pose is None
                or height is None
                or not math.isfinite(height)
                or height <= 0
            ):
                hold(drone)
                if now - last_ok > cfg.pose_lost_timeout:
                    YASMIN_LOG_ERROR(
                        f"{tag} no {'pose' if pose is None else 'lidar'} reading "
                        f"for {cfg.pose_lost_timeout}s"
                    )
                    return False
                time.sleep(_LOOP_PERIOD)
                continue
            last_ok = now

            if height <= cfg.blind_drop_altitude:
                hold(drone)
                YASMIN_LOG_INFO(
                    f"{tag} lidar {height:.2f} m <= {cfg.blind_drop_altitude:.2f} m "
                    f"at ({pose.x:.2f}, {pose.y:.2f}), releasing"
                )
                return True

            forward, left = takeoff_to_body(base[0] - pose.x, base[1] - pose.y, pose)
            vx = pid_forward.update(-forward)
            vy = pid_left.update(-left)
            vyaw = clamp(-cfg.yaw_kp * wrap_angle(pose.yaw - deliver_yaw), cfg.yaw_rate_max)
            err = math.hypot(forward, left)
            vz = -cfg.descend_speed if err <= cfg.blind_drop_xy_tolerance else 0.0

            if now - last_log >= 1.0:
                last_log = now
                YASMIN_LOG_INFO(
                    f"{tag} err fwd {forward:+.2f} left {left:+.2f} | lidar {height:.2f} "
                    f"vision h {pose.z - base[2]:.2f} | cmd {vx:+.2f} {vy:+.2f} {vz:+.2f}"
                )
            drone.move_velocity(vx, vy, vz, vyaw)
            time.sleep(_LOOP_PERIOD)

        YASMIN_LOG_WARN(f"{tag} timeout after {cfg.blind_drop_timeout}s")
        return False
    finally:
        try:
            if drone.is_armed:
                hold(drone)
        except Exception:
            ...
