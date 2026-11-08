from __future__ import annotations

import math
from typing import Optional
from collections_abc import Sequence

from nectar.control.vehicle.types import LocalTarget

from mapping_v3.config import Config
from mapping_v3.custom_types import DetectionDict, Point2, XY, TakeoffPose


def meters_per_pixel(altitude: float, cfg: Config) -> tuple[float, float]:
    cover_w = 2.0 * altitude * math.tan(math.radians(cfg.camera_fov_h / 2.0))
    cover_h = 2.0 * altitude * math.tan(math.radians(cfg.camera_fov_v / 2.0))
    return cover_w / cfg.camera_width, cover_h / cfg.camera_height


def estimate_position(
    detection: DetectionDict,
    drone_x: float,
    drone_y: float,
    altitude: float,
    cfg: Config,
) -> XY:
    """Pixel center → takeoff-frame (x, y)."""
    px, py = detection["center"]
    offset_x = px - cfg.image_center_x
    offset_y = py - (cfg.image_center_y + cfg.image_offset_y)
    mpp_x, mpp_y = meters_per_pixel(altitude, cfg)
    return (
        drone_x + cfg.image_to_body_x_sign * offset_y * mpp_y,
        drone_y + cfg.image_to_body_y_sign * (-offset_x) * mpp_x,
    )


def centering_error(detection: DetectionDict, cfg: Config) -> tuple[float, float]:
    cx, cy = detection["center"]
    return (
        cx - cfg.image_center_x,
        cy - (cfg.image_center_y + cfg.image_offset_y),
    )


def saturate(value: float, vmin: float, vmax: float) -> float:
    """Clamp |value| into [vmin, vmax]; below vmin → 0."""
    if value == 0.0:
        return 0.0
    mag = abs(value)
    if mag < vmin:
        return 0.0
    return min(vmax, mag) * (1.0 if value > 0 else -1.0)


def body_velocity_xy(
    err_x: float,
    err_y: float,
    cfg: Config,
    gain_scale: float = 1.0,
) -> tuple[float, float]:
    """Pixel error → body FLU (vx, vy); same axis signs as estimate_position."""
    g = cfg.centering_p_gain * gain_scale
    vx = saturate(
        cfg.image_to_body_x_sign * err_y * g,
        cfg.centering_vel_min,
        cfg.centering_vel_max,
    )
    vy = saturate(
        cfg.image_to_body_y_sign * (-err_x) * g,
        cfg.centering_vel_min,
        cfg.centering_vel_max,
    )
    return vx, vy


def detections_as_dicts(result: object) -> list[DetectionDict]:
    out: list[DetectionDict] = []
    for d in result:  # type: ignore[attr-defined]
        center: Point2 = (float(d.center[0]), float(d.center[1]))
        out.append(
            {
                "center": center,
                "confidence": float(d.confidence),
                "class_id": int(d.class_id),
                "bbox": d.bbox,
                "area": int(d.area),
            }
        )
    return out


def nearest_to_lock(
    detections: Sequence[DetectionDict],
    drone_x: float,
    drone_y: float,
    altitude: float,
    cfg: Config,
    lock_xy: XY,
    max_dist: float,
) -> tuple[Optional[DetectionDict], Optional[XY], float]:
    """Nearest lock candidate within max_dist; prefer higher confidence."""
    candidates: list[tuple[DetectionDict, XY, float]] = []
    nearest_d = float("inf")
    for det in detections:
        est = estimate_position(det, drone_x, drone_y, altitude, cfg)
        d = math.hypot(est[0] - lock_xy[0], est[1] - lock_xy[1])
        nearest_d = min(nearest_d, d)
        if d <= max_dist:
            candidates.append((det, est, d))
    if not candidates:
        return None, None, nearest_d
    best, best_est, best_d = max(
        candidates,
        key=lambda t: (t[0]["confidence"], -t[2]),
    )
    return best, best_est, best_d


def rotate(x: float, y: float, angle: float) -> XY:
    """Rotate (x, y) counter-clockwise by `angle`."""
    c, s = math.cos(angle), math.sin(angle)
    return (c * x - s * y, s * x + c * y)


def body_to_takeoff(forward: float, left: float, yaw: float) -> XY:
    """Body-frame vector -> takeoff-frame vector (no translation)."""
    return rotate(forward, left, yaw)


def takeoff_to_world(x: float, y: float, z: float, home: LocalTarget) -> LocalTarget:
    """Takeoff-frame point -> ENU LocalTarget facing the takeoff heading."""
    from nectar.control.vehicle.types import LocalTarget, Vec3

    ex, ey = rotate(x, y, home.yaw)
    return LocalTarget(
        position=Vec3(home.position.x + ex, home.position.y + ey, home.position.z + z),
        yaw=home.yaw,
    )


def pixel_to_body(u: float, v: float, altitude: float, cfg: Config) -> XY:
    """Ground point seen at pixel (u, v) -> (forward, left) offset from the drone.

    Image top is the drone nose and image right is the drone right, so a point
    above the image center is ahead (+forward) and a point right of the center
    is to the right (-left).
    """
    mpp_x, mpp_y = meters_per_pixel(altitude, cfg)
    forward = -(v - cfg.image_center_y) * mpp_y + cfg.image_offset_x
    left = -(u - cfg.image_center_x) * mpp_x
    return forward, left


def pixel_to_takeoff(
    u: float, v: float, altitude: float, pose: XY, yaw: float, cfg: Config
) -> XY:
    """Ground point seen at pixel (u, v) -> position in the takeoff frame."""
    forward, left = pixel_to_body(u, v, altitude, cfg)
    dx, dy = body_to_takeoff(forward, left, yaw)
    return pose[0] + dx, pose[1] + dy
