"""Visual servo over a target, descend once centered, then land.

Port of mapping_v2 ApproachBase, shared by PICKUP_PACKAGE ("package") and
DELIVER_PACKAGE ("cross" on the delivery base).
Detections come from the camera callback (Initialize._vision_callback), which
already returns (Detection, (x, y, z)) in the takeoff frame.
"""

from __future__ import annotations

import math
import time
from traceback import format_exc
from typing import Literal, Optional

from nectar.control import AltitudeSource, PIDController
from nectar.control.vehicle.drone import VehicleDrone
from nectar.control.vehicle.types import LocalTarget
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard

from pkg_delivery.config import Config
from pkg_delivery.navigation.common import hold
from pkg_delivery.navigation.frames import (
    TakeoffPose,
    clamp,
    current_pose,
    takeoff_to_body,
    wrap_angle,
)

Point3D = tuple[float, float, float]

_RESULT_KEY = {"package": "pkg_result", "base": "base_result", "cross": "cross_result"}


def _make_pid(cfg: Config) -> PIDController:
    return PIDController(
        kp=cfg.approach_kp,
        ki=cfg.approach_ki,
        kd=cfg.approach_kd,
        output_limits=(-cfg.approach_vel_max, cfg.approach_vel_max),
        integral_limits=(-cfg.approach_integral_limit, cfg.approach_integral_limit),
    )


def _height_above(
    drone: VehicleDrone, pose: TakeoffPose, lock: Point3D, cfg: Config
) -> Optional[float]:
    if cfg.surface_alt_source == "lidar":
        return drone.get_altitude(AltitudeSource.LIDAR)
    return pose.z - lock[2]


def _package_yaw_error_deg(detection, min_aspect: float) -> Optional[float]:
    """OBB long-axis error in degrees, wrapped to [-90, 90). 0 = aligned.

    Aligned means the package long side is vertical in the image (along the
    drone x axis). Returns None when the box is too close to square
    (long/short < min_aspect): YOLO then swaps which side is "long" between
    frames and the angle jumps by 90 degrees.
    """
    angle = getattr(detection, "angle", None)
    corners = getattr(detection, "corners", None)
    if angle is None or not math.isfinite(angle) or corners is None:
        return None
    a = math.dist(corners[0], corners[1])
    b = math.dist(corners[1], corners[2])
    if min(a, b) <= 0 or max(a, b) / min(a, b) < min_aspect:
        return None
    return math.degrees(angle) % 180.0 - 90.0


def approach_and_land(
    blackboard: Blackboard,
    target: Point3D,
    detector: Literal["package", "base", "cross"],
    align_yaw: bool,
    offset_forward: float = 0.0,
    offset_left: float = 0.0,
) -> Optional[Point3D]:
    """Center over `target` (takeoff frame), descend, land. Returns the final lock or None.

    vz stays 0 until the target is within `center_tolerance` (and, with
    align_yaw, the package OBB within `pickup_yaw_tolerance_deg`) for
    `center_confirm_frames` frames; then vz = -descend_speed while the error
    stays within `descend_tolerance`. Below `landing_altitude` it calls land().
    """
    drone: VehicleDrone = blackboard.get("drone")
    camera: ImageHandler = blackboard.get("camera")
    cfg: Config = blackboard.get("config")
    home: LocalTarget = blackboard.get("takeoff_pose")
    key = _RESULT_KEY[detector]
    tag = f"[{detector.upper()} APPROACH]"

    lock: Point3D = tuple(target)
    anchor = lock  # targets don't move: never follow a detection away from here
    blackboard.set("active_surface_height", lock[2])
    blackboard.set("active_detector", detector)

    pid_forward, pid_left = _make_pid(cfg), _make_pid(cfg)
    map_yaw = math.radians(cfg.map_yaw_deg)
    start = last_seen = last_log = time.monotonic()
    centered = 0
    descending = False
    yaw_aligned = False  # last reliable yaw verdict (pickup only)

    try:
        while time.monotonic() - start < cfg.approach_timeout:
            data = camera.take_photo(wait_for_new=True)
            pose = current_pose(drone, home)
            if not isinstance(data, dict) or pose is None:
                hold(drone)
                if time.monotonic() - last_seen > cfg.lost_timeout:
                    YASMIN_LOG_ERROR(f"{tag} no frame/pose for {cfg.lost_timeout}s")
                    return None
                continue

            # Nearest detection to the lock (as mapping_v2), within lock_radius
            # of both the lock and the initial target: in Gazebo the lock
            # walked 2 m chasing a false "package" on the drone's own leg,
            # which moves with the drone. Overlapping OBBs of the same object
            # (centers within 5 cm) are broken by confidence.
            objects = data.get(key) or []
            match = None
            best_d = cfg.lock_radius
            best_conf = -1.0
            for det, est in objects:
                d = math.hypot(est[0] - lock[0], est[1] - lock[1])
                conf = getattr(det, "confidence", 0.0)
                if (
                    d > cfg.lock_radius
                    or math.hypot(est[0] - anchor[0], est[1] - anchor[1])
                    > cfg.lock_radius
                ):
                    continue
                if d < best_d - 0.05 or (abs(d - best_d) <= 0.05 and conf > best_conf):
                    match, best_d, best_conf = (det, est), min(d, best_d), conf

            if match is None:
                hold(drone)
                centered, descending = 0, False
                pid_forward.reset()
                pid_left.reset()
                if time.monotonic() - last_seen > cfg.lost_timeout:
                    YASMIN_LOG_ERROR(
                        f"{tag} target lost near ({lock[0]:.2f}, {lock[1]:.2f})"
                    )
                    return None
                continue

            det, est = match
            lock = (est[0], est[1], lock[2])  # surface height is known, keep it
            last_seen = time.monotonic()

            # Convert the target vector to body FLU, then apply offsets in drone axes.
            forward, left = takeoff_to_body(lock[0] - pose.x, lock[1] - pose.y, pose)
            forward += offset_forward
            left += offset_left
            # PIDController returns kp * (setpoint - measurement); the
            # measurement is -offset, so the output points towards the target.
            vx = pid_forward.update(-forward)
            vy = pid_left.update(-left)
            err = math.hypot(forward, left)

            yaw_ok = True
            yaw_err_deg = None
            if align_yaw:
                yaw_err_deg = _package_yaw_error_deg(det, cfg.pickup_min_aspect)
                if yaw_err_deg is None:
                    vyaw = 0.0  # unreliable angle: don't turn, keep the last verdict
                else:
                    yaw_aligned = abs(yaw_err_deg) <= cfg.pickup_yaw_tolerance_deg
                    vyaw = clamp(
                        -cfg.pickup_yaw_sign * cfg.yaw_kp * math.radians(yaw_err_deg),
                        cfg.yaw_rate_max,
                    )
                yaw_ok = yaw_aligned
            else:
                # Hold the mapping heading.
                vyaw = clamp(
                    -cfg.yaw_kp * wrap_angle(pose.yaw - map_yaw), cfg.yaw_rate_max
                )

            centered = centered + 1 if (err <= cfg.center_tolerance and yaw_ok) else 0
            if centered >= cfg.center_confirm_frames:
                descending = True
            if err > cfg.descend_tolerance:
                descending = False
            vz = -cfg.descend_speed if descending else 0.0

            height = _height_above(drone, pose, lock, cfg)
            if height is not None and height <= cfg.landing_altitude:
                vz = 0.0
                if descending:
                    hold(drone)
                    YASMIN_LOG_INFO(
                        f"{tag} centered at {height:.2f} m over "
                        f"({lock[0]:.2f}, {lock[1]:.2f}), landing"
                    )
                    if not drone.land():
                        YASMIN_LOG_ERROR(f"{tag} land command failed")
                        return None
                    return lock

            now = time.monotonic()
            if now - last_log >= 1.0:
                last_log = now
                YASMIN_LOG_INFO(
                    f"{tag} err fwd {forward:+.2f} left {left:+.2f} | "
                    f"h {height if height is not None else float('nan'):.2f} | "
                    f"yaw err {yaw_err_deg if yaw_err_deg is not None else float('nan'):+.1f} "
                    f"conf {best_conf:.2f} | "
                    f"centered {centered} | cmd {vx:+.2f} {vy:+.2f} {vz:+.2f} {vyaw:+.2f}"
                )
            drone.move_velocity(vx, vy, vz, vyaw)

        YASMIN_LOG_WARN(f"{tag} timeout after {cfg.approach_timeout}s")
        return None
    except Exception:
        YASMIN_LOG_ERROR(f"{tag} failed:\n{format_exc()}")
        return None
    finally:
        try:
            if drone.is_armed:
                hold(drone)
        except Exception:
            ...
        blackboard.set("active_detector", "none")
