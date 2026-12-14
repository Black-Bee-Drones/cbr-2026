import math
import time

import cv2
import numpy as np
import yasmin
from collections.abc import Sequence
from typing import Optional

from mapping_v2.config import Config
from mapping_v2.custom_types import XY, VisitedBase
from nectar.ai import Detection, DetectionResult, Detector
from nectar.vision import ImageHandler

def pixel_to_takeoff_frame(altitude: float, drone_pose: tuple, yaw, config: Config):
    # Function to get the relative position from takeoff
    # Copiando do Marco do indoor imav
    u = config.image_center_x
    v = config.image_center_y
    x_drone, y_drone = (
        drone_pose  # TODO: criar dps um utils pra colocar essas funcoes (ppm, pttf)
    )
    altitude = altitude

    width = config.camera_width
    height = config.camera_height

    hfov = math.radians(config.camera_fov_h)  # graus -> radianos
    vfov = math.radians(config.camera_fov_v)

    du_px = u - (width / 2.0)
    dv_px = (height / 2.0) - v

    dx_cam = dv_px * (math.tan(vfov / 2.0) * altitude) / (height / 2.0)
    dy_cam = du_px * (math.tan(hfov / 2.0) * altitude) / (width / 2.0)

    dx_world = dx_cam * math.cos(yaw) - dy_cam * math.sin(yaw)
    dy_world = dx_cam * math.sin(yaw) + dy_cam * math.cos(yaw)
    return (x_drone + dx_world, y_drone + dy_world)


def ppm(altitude: float, fov_deg: float, width: float):
    # PIXEL PER METER CALCULATION
    half_fov_rad = math.radians(fov_deg / 2.0)
    return width / (2.0 * max(altitude, 0.1) * math.tan(half_fov_rad))


def draw_telemetry_overlay(
    img: np.ndarray, t: dict, out_limit: float = 0.44, arrow_px: int = 80
) -> np.ndarray:
    """Returns a copy of `img` with the centering telemetry drawn on it.

    Keys in `t`: phase, alt, found, target_x, target_y, err_x_px, err_y_px,
    err_x_m, err_y_m, out_x, out_y, out_z
    """
    out = img.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2  # setpoint = center of the camera

    yellow = (0, 255, 255)
    red = (0, 0, 255)
    cyan = (255, 255, 0)
    magenta = (255, 0, 255)
    white = (255, 255, 255)

    # setpoint (camera center)
    cv2.drawMarker(out, (cx, cy), yellow, cv2.MARKER_CROSS, 30, 2)
    cv2.circle(out, (cx, cy), 6, yellow, 1)

    # base position + error vector (camera center -> bounding box center)
    if t["found"]:
        tx, ty = int(round(t["target_x"])), int(round(t["target_y"]))
        cv2.circle(out, (tx, ty), 8, red, 2)
        cv2.arrowedLine(out, (cx, cy), (tx, ty), red, 2, tipLength=0.15)
        cv2.line(out, (cx, cy), (tx, cy), cyan, 1)  # x error
        cv2.line(out, (tx, cy), (tx, ty), cyan, 1)  # y error

    # PID output arrow (image-x <- pid_x, image-y <- pid_y)
    lim = max(out_limit, 1e-6)
    ax = int(np.clip(t["out_x"] / lim, -1.0, 1.0) * arrow_px)
    ay = int(np.clip(t["out_y"] / lim, -1.0, 1.0) * arrow_px)
    cv2.arrowedLine(out, (cx, cy), (cx + ax, cy + ay), magenta, 3, tipLength=0.25)

    # text panel
    scale = max(0.45, h / 1000.0)
    thick = 1 if scale < 0.8 else 2
    line_h = int(28 * scale) + 4
    lines = [
        f"phase {t['phase']} | alt {t['alt']:.2f} m",
        "base: FOUND" if t["found"] else "base: NOT FOUND",
        f"setpoint: ({cx},{cy}) px  err=0",
        (
            f"base: ({t['target_x']:.0f},{t['target_y']:.0f}) px"
            if t["found"]
            else "base: --"
        ),
        f"err px: x={t['err_x_px']:+.1f} y={t['err_y_px']:+.1f}",
        f"err m : x={t['err_x_m']:+.3f} y={t['err_y_m']:+.3f}",
        f"pid out: x={t['out_x']:+.3f} y={t['out_y']:+.3f} z={t['out_z']:+.2f}",
    ]
    pad = 6
    panel_w = (
        max(
            cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
            for s in lines
        )
        + 2 * pad
    )
    panel_h = line_h * len(lines) + pad
    panel_w = min(panel_w, w)
    panel_h = min(panel_h, h)
    roi = out[0:panel_h, 0:panel_w]
    out[0:panel_h, 0:panel_w] = cv2.addWeighted(roi, 0.4, np.zeros_like(roi), 0.6, 0)
    for i, s in enumerate(lines):
        cv2.putText(
            out,
            s,
            (pad, line_h * (i + 1) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            white,
            thick,
            cv2.LINE_AA,
        )

    # legend (bottom-left)
    for i, (name, col) in enumerate(
        [("setpoint", yellow), ("error", red), ("pid out", magenta)]
    ):
        y = h - 10 - i * line_h
        cv2.rectangle(out, (pad, y - int(14 * scale)), (pad + 14, y), col, -1)
        cv2.putText(
            out,
            name,
            (pad + 22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            white,
            thick,
            cv2.LINE_AA,
        )
    return out

def is_duplicate(
    estimated: XY,
    visited: Sequence[VisitedBase],
    radius: float,
) -> bool:
    """
    Check if an estimated detection position is within a
    given radius of any visited base.
    """
    est_x, est_y = estimated
    for base in visited:
        dist = math.hypot(est_x - base["x"], est_y - base["y"])
        if dist <= radius:
            return True
    return False

def meters_per_pixel(altitude: float, cfg: Config) -> tuple[float, float]:
    """
    Calculate the real-world distance (in meters) represented by a single pixel.
    """
    cover_w = 2.0 * altitude * math.tan(math.radians(cfg.camera_fov_h / 2.0))
    cover_h = 2.0 * altitude * math.tan(math.radians(cfg.camera_fov_v / 2.0))
    return (cover_w / cfg.camera_width), (cover_h / cfg.camera_height)


def detection_to_takeoff(
    detection: Detection,
    drone_x: float,
    drone_y: float,
    altitude: float,
    cfg: Config,
) -> XY:
    """
    Convert a detection's pixel center to physical coordinates in the takeoff frame.
    Considers ENU coordinates.
    """
    px, py = detection.center
    offset_x = px - cfg.image_center_x
    offset_y = py - cfg.image_center_y
    mpp_x, mpp_y = meters_per_pixel(altitude, cfg)
    return (
        drone_x - offset_y * mpp_y,  # NOTE: verify
        drone_y - offset_x * mpp_x,
    )


def confirm_detections(
    handler: ImageHandler,
    detector: Detector,
    cfg: Config,
) -> tuple[Optional[list[Detection]], Optional[object], Optional[object]]:
    """
    Capture and confirm object detections over multiple consecutive frames.
    """
    for i in range(cfg.detect_warmup_frames):
        frame = handler.take_photo()
        yasmin.YASMIN_LOG_INFO(
            f"Warmup frame discarded {i + 1}/{cfg.detect_warmup_frames}"
            + (" (no frame)" if frame is None else "")
        )

    confirm = 0
    latest: list[Detection] = []
    last_frame = None
    last_result = None
    deadline = time.time() + cfg.detect_confirm_timeout

    while time.time() < deadline:
        frame = handler.take_photo()
        if frame is None:
            yasmin.YASMIN_LOG_INFO("No frame during confirm (confirm reset)")
            confirm = 0
            latest = []
            last_result = None
            continue

        result: DetectionResult = detector.detect(frame, conf=cfg.yolo_conf)
        detections: list[Detection] = result.detections
        if not detections:
            yasmin.YASMIN_LOG_INFO(
                f"NO DETECTION (confirm reset {confirm}/{cfg.detect_confirm_frames})"
            )
            confirm = 0
            latest = []
            last_result = None
            continue

        confirm += 1
        latest = detections
        last_frame = frame
        last_result = result
        yasmin.YASMIN_LOG_INFO(
            f"DETECTION CONFIRMED {confirm}/{cfg.detect_confirm_frames} "
            f"(n={len(detections)}, "
            f"best_conf={max(d.confidence for d in detections):.2f})"
        )
        if confirm >= cfg.detect_confirm_frames:
            return latest, last_frame, last_result

    yasmin.YASMIN_LOG_INFO(
        f"Detection not confirmed within {cfg.detect_confirm_timeout:.1f}s "
        f"(last streak {confirm}/{cfg.detect_confirm_frames})"
    )
    return None, last_frame, last_result
