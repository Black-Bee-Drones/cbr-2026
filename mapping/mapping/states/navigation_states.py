from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple

import yasmin
from nectar.ai import Detector
from nectar.control import AltitudeSource, MoveReference, NavigationMethod
from nectar.control.vehicle.drone import VehicleDrone
from nectar.vision import ImageHandler
from nectar.ai import DetectionResult, Detection
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from mapping.config import Config
from mapping.custom_types import VisitedBase, Waypoint, XY, XYZ
from mapping.utils.grid import Grid
from mapping.utils.pose import drone_xy_takeoff


def _is_duplicate(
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
        dist = math.hypot(est_x-base["x"], est_y-base["y"])
        if dist <= radius:
            return True
    return False


def meters_per_pixel(altitude: float, cfg: Config) -> Tuple[float, float]:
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
        drone_x - offset_y * mpp_y,
        drone_y - offset_x * mpp_x,
    )


def _confirm_detections(
    handler: ImageHandler,
    detector: Detector,
    cfg: Config,
) -> Tuple[Optional[List[Detection]], Optional[object], Optional[object]]:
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
    latest: List[Detection] = []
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
        detections: List[Detection] = result.detections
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


class NavigateToWaypoint(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, "ALL_COMPLETE", ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        if "drone" not in blackboard or blackboard["drone"] is None:
            yasmin.YASMIN_LOG_ERROR("Navigate: drone missing on blackboard")
            return ABORT
        if "grid" not in blackboard or blackboard["grid"] is None:
            yasmin.YASMIN_LOG_ERROR("Navigate: grid missing on blackboard")
            return ABORT

        drone: VehicleDrone = blackboard["drone"]
        grid: Grid = blackboard["grid"]
        cfg: Config = blackboard["config"]
        visited: List[VisitedBase] = blackboard["visited_bases"]

        if len(visited) >= cfg.bases:
            yasmin.YASMIN_LOG_INFO(
                f"Navigate: visited {len(visited)} bases (max {cfg.bases})"
            )
            return "ALL_COMPLETE"

        is_returning: bool = blackboard["return_to_waypoint"]
        target: Optional[Waypoint] = None
        if is_returning:
            target = blackboard["current_target_waypoint"]
            blackboard["return_to_waypoint"] = False
            yasmin.YASMIN_LOG_INFO(
                f"Navigate: returning to wp #{target['index']} for extra bases"
            )
        else:
            target = grid.get_waypoint()
            if target is None:
                yasmin.YASMIN_LOG_INFO("Navigate: no more waypoints in grid")
                return "ALL_COMPLETE"
            blackboard["current_target_waypoint"] = target

        try:
            yasmin.YASMIN_LOG_INFO(
                f"Navigate: reaching wp[{target['index']:02}] "
                f"at (x={target['x']:.2f}, y={target['y']:.2f})"
            )
            ok: bool = drone.move_to(
                x=target["x"],
                y=target["y"],
                z=cfg.search_alt,
                reference=MoveReference.TAKEOFF,
                altitude_source=AltitudeSource.VISION,
                method=NavigationMethod.PID,
                precision=cfg.position_tolerance,
                timeout=cfg.search_timeout,
            )
            drone.move_velocity(0.0, 0.0, 0.0, 0.0)

            if not ok:
                yasmin.YASMIN_LOG_ERROR(
                    f"Navigate: failed to reach wp[{target['index']:02}] "
                    f"at (x={target['x']:.2f}, y={target['y']:.2f})"
                )
                return ABORT

            if not is_returning:
                grid.go_to_next()

            return SUCCEED

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Navigate failed: {e}")
            return ABORT


class CaptureAndDetect(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, "DETECTION_FOUND", ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        required = ("drone", "detector", "image_handler", "config", "grid")
        if not all(k in blackboard and blackboard[k] is not None for k in required):
            yasmin.YASMIN_LOG_ERROR("Capture: missing blackboard resources")
            return ABORT
        if (
            "current_target_waypoint" not in blackboard
            or blackboard["current_target_waypoint"] is None
        ):
            yasmin.YASMIN_LOG_ERROR("Capture: no current_target_waypoint")
            return ABORT

        drone: VehicleDrone = blackboard["drone"]
        detector: Detector = blackboard["detector"]
        handler: ImageHandler = blackboard["image_handler"]
        cfg: Config = blackboard["config"]
        waypoint: Waypoint = blackboard["current_target_waypoint"]
        takeoff_xyz: XYZ = blackboard["takeoff_xyz"]
        takeoff_yaw: float = blackboard["takeoff_yaw"]
        visited: List[VisitedBase] = blackboard["visited_bases"]
        
        try:
            handler.open()
            detections, frame, det_result = _confirm_detections(
                handler, detector, cfg
            )

            if detections is None:
                return SUCCEED

            drone_x, drone_y = drone_xy_takeoff(drone, takeoff_xyz, takeoff_yaw)
            altitude: Optional[float] = drone.get_altitude(AltitudeSource.LIDAR)
            
            if altitude is None:
                yasmin.YASMIN_LOG_ERROR(
                    "LIDAR: Could not get altitude, using .cfg"
                )
                altitude = cfg.search_alt

            moving_forward: bool = (waypoint["column"]%2)   # Coluna do waypoint anterior
            ordered = sorted(
                detections,
                key=lambda d: (
                    -d.center[1] if moving_forward else d.center[1],
                    -d.center[0],
                )
            )

            valid = []  # Detection object and its estimate position
            for det in ordered:
                est = detection_to_takeoff(det, drone_x, drone_y, altitude, cfg)
                if _is_duplicate(est, visited, cfg.duplicate_radius):
                    continue
                valid.append((det, est))
                yasmin.YASMIN_LOG_INFO(
                    f"[wp={waypoint["index"]}] VALID BASE #{len(valid)}: est_pos=({est[0]:.2f}, {est[1]:.2f}) "
                    f"conf= {det.confidence:.2f}"
                )

            if len(ordered) > 1:
                yasmin.YASMIN_LOG_INFO(
                    f"CAPTURE MULTI-DET n={len(ordered)} "
                    f"valid={len(valid)} at drone=({drone_x}, {drone_y})"
                )

            if not valid:
                yasmin.YASMIN_LOG_INFO(
                    "ALL detections filtered as DUPLICATES, continuing search"
                )
                return SUCCEED

            chosen, (est_x, est_y) = valid[0]
            blackboard["current_detection"] = chosen
            blackboard["return_to_waypoint"] = (len(valid) > 1)
            yasmin.YASMIN_LOG_INFO(
                f"CaptureAndDetect: DETECTION FOUND! Current detection: est=({est_x}, {est_y})"
            )

            return "DETECTION_FOUND"

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"CaptureAndDetect failed: {e}")
            return ABORT
        finally:
            try:
                handler.close()
            except Exception:
                pass
