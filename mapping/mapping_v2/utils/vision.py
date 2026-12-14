from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from mapping_v2.config import Config
from mapping_v2.custom_types import DetectionDict, Point2, XY


def meters_per_pixel(altitude: float, cfg: Config) -> Tuple[float, float]:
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


def centering_error(detection: DetectionDict, cfg: Config) -> Tuple[float, float]:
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
) -> Tuple[float, float]:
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


def detections_as_dicts(result: object) -> List[DetectionDict]:
    out: List[DetectionDict] = []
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
) -> Tuple[Optional[DetectionDict], Optional[XY], float]:
    """Nearest lock candidate within max_dist; prefer higher confidence."""
    candidates: List[Tuple[DetectionDict, XY, float]] = []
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
