from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple

import yasmin
from nectar.ai import Detector
from nectar.control import AltitudeSource, MoveReference, NavigationMethod
from nectar.control.vehicle.drone import VehicleDrone
from nectar.vision import ImageHandler
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from mapping.config import Config
from mapping.types import DetectionDict, IgnoredBase, VisitedBase, Waypoint, XY, XYZ
from mapping.utils.grid import Grid
from mapping.utils.pose import drone_xy_takeoff
from mapping.utils.debug_frames import emit_stage, make_debug_session
from mapping.utils.vision import detections_as_dicts, estimate_position


def _nearest_xy(
    estimated: XY,
    points: Sequence[VisitedBase] | Sequence[IgnoredBase],
) -> Tuple[Optional[object], float]:
    nearest = None
    best_d = float("inf")
    for base in points:
        d = math.hypot(estimated[0] - base["x"], estimated[1] - base["y"])
        if d < best_d:
            best_d = d
            nearest = base
    return nearest, best_d


def _is_duplicate(
    estimated: XY,
    visited: Sequence[VisitedBase],
    ignored: Sequence[IgnoredBase],
    radius: float,
) -> bool:
    nearest, distance = _nearest_xy(estimated, visited)
    if nearest is not None and distance < radius:
        is_home = abs(nearest["x"]) < 1e-6 and abs(nearest["y"]) < 1e-6
        tag = "home" if is_home else "visited"
        yasmin.YASMIN_LOG_INFO(
            f"Skip {tag} duplicate at ({estimated[0]:.2f}, {estimated[1]:.2f}) "
            f"(distance={distance:.2f}m < {radius:.2f}m from "
            f"({nearest['x']:.2f}, {nearest['y']:.2f}))"
        )
        return True

    nearest_ign, dist_ign = _nearest_xy(estimated, ignored)
    if nearest_ign is not None and dist_ign < radius:
        yasmin.YASMIN_LOG_INFO(
            f"Skip ignored (failed center) at ({estimated[0]:.2f}, {estimated[1]:.2f}) "
            f"(distance={dist_ign:.2f}m < {radius:.2f}m from "
            f"({nearest_ign['x']:.2f}, {nearest_ign['y']:.2f}))"
        )
        return True
    return False


def _confirm_detections(
    handler: ImageHandler,
    detector: Detector,
    cfg: Config,
) -> Tuple[Optional[List[DetectionDict]], Optional[object], Optional[object]]:
    for i in range(cfg.detect_warmup_frames):
        frame = handler.take_photo()
        yasmin.YASMIN_LOG_INFO(
            f"Warmup frame discarded {i + 1}/{cfg.detect_warmup_frames}"
            + (" (no frame)" if frame is None else "")
        )

    confirm = 0
    latest: List[DetectionDict] = []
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

        result = detector.detect(frame, conf=cfg.yolo_conf)
        detections = detections_as_dicts(result)
        if not detections:
            yasmin.YASMIN_LOG_INFO(
                f"No detection (confirm reset {confirm}/{cfg.detect_confirm_frames})"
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
            f"Detection confirm {confirm}/{cfg.detect_confirm_frames} "
            f"(n={len(detections)}, "
            f"best_conf={max(d['confidence'] for d in detections):.2f})"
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

        target: Optional[Waypoint]
        if blackboard["return_to_waypoint"]:
            target = blackboard["current_target_waypoint"]
            if target is None:
                yasmin.YASMIN_LOG_ERROR("Navigate: return requested but no waypoint")
                return ABORT
            blackboard["return_to_waypoint"] = False
            yasmin.YASMIN_LOG_INFO(
                f"Return to waypoint {target['index']} for more bases"
            )
        else:
            current: Optional[Waypoint] = blackboard["current_target_waypoint"]
            if current is not None:
                grid.mark_waypoint_visited(current["index"])

            visited: List[VisitedBase] = blackboard["visited_bases"]
            max_bases: int = blackboard["max_bases_to_visit"]
            if len(visited) >= max_bases:
                yasmin.YASMIN_LOG_INFO("All bases visited")
                return "ALL_COMPLETE"

            target = grid.get_next_waypoint()
            if target is None:
                yasmin.YASMIN_LOG_INFO("Grid complete")
                return "ALL_COMPLETE"

            blackboard["current_target_waypoint"] = target
            grid.advance_to_next()
            yasmin.YASMIN_LOG_INFO(
                f"Nav to wp {target['index']} ({target['x']:.2f}, {target['y']:.2f})"
            )

        try:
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
            drone.delay(0.5)
            if not ok:
                yasmin.YASMIN_LOG_ERROR("Waypoint navigation failed")
                return ABORT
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
        grid: Grid = blackboard["grid"]
        takeoff_xyz: XYZ = blackboard["takeoff_xyz"]
        takeoff_yaw: float = blackboard["takeoff_yaw"]
        visited: List[VisitedBase] = blackboard["visited_bases"]
        ignored: List[IgnoredBase] = (
            blackboard["ignored_bases"] if "ignored_bases" in blackboard else []
        )
        debug_root = blackboard["debug_root"] if "debug_root" in blackboard else None

        try:
            handler.open()
            yasmin.YASMIN_LOG_INFO(
                f"Capture debounce: warmup={cfg.detect_warmup_frames}, "
                f"confirm={cfg.detect_confirm_frames}, "
                f"timeout={cfg.detect_confirm_timeout:.1f}s"
            )
            detections, frame, det_result = _confirm_detections(
                handler, detector, cfg
            )
            if detections is None:
                return SUCCEED

            drone_x, drone_y = drone_xy_takeoff(drone, takeoff_xyz, takeoff_yaw)
            altitude: Optional[float] = drone.get_altitude(AltitudeSource.LIDAR)
            if altitude is None or altitude <= 0.05:
                altitude = cfg.search_alt

            direction = waypoint["direction"] if "direction" in waypoint else ""
            moving_forward = direction in ("FORWARD", "RIGHT")
            ordered = sorted(
                detections,
                key=lambda d: (
                    -d["center"][1] if moving_forward else d["center"][1],
                    -d["center"][0],
                ),
            )

            valid: List[DetectionDict] = []
            for det in ordered:
                est = estimate_position(det, drone_x, drone_y, altitude, cfg)
                det["estimated_position"] = est
                if _is_duplicate(est, visited, ignored, cfg.duplicate_radius):
                    continue
                valid.append(det)
                yasmin.YASMIN_LOG_INFO(
                    f"Valid base est ({est[0]:.2f}, {est[1]:.2f}) "
                    f"conf={det['confidence']:.2f}"
                )

            if len(ordered) > 1:
                yasmin.YASMIN_LOG_INFO(
                    f"Capture multi-det n={len(ordered)} "
                    f"valid={len(valid)} at drone=({drone_x:.2f},{drone_y:.2f})"
                )
                for i, det in enumerate(ordered):
                    est = det["estimated_position"]
                    status = "valid" if det in valid else "filtered"
                    yasmin.YASMIN_LOG_INFO(
                        f"  [{i}] {status} est=({est[0]:.2f},{est[1]:.2f}) "
                        f"px=({det['center'][0]:.0f},{det['center'][1]:.0f}) "
                        f"conf={det['confidence']:.2f}"
                    )

            if not valid:
                yasmin.YASMIN_LOG_INFO(
                    "All detections filtered as duplicates, continuing search"
                )
                return SUCCEED

            chosen = valid[0]
            blackboard["current_detection"] = chosen
            blackboard["return_to_waypoint"] = len(valid) > 1

            est_x, est_y = chosen["estimated_position"]
            b = grid.get_grid_bounds()
            if not (
                b["min_x"] <= est_x <= b["max_x"]
                and b["min_y"] <= est_y <= b["max_y"]
            ):
                yasmin.YASMIN_LOG_WARN(
                    f"Estimate ({est_x:.2f}, {est_y:.2f}) outside grid "
                    f"x=[{b['min_x']:.2f},{b['max_x']:.2f}] "
                    f"y=[{b['min_y']:.2f},{b['max_y']:.2f}] — using raw estimate"
                )

            try_id = (
                blackboard["debug_try_seq"] + 1
                if "debug_try_seq" in blackboard
                else 1
            )
            blackboard["debug_try_seq"] = try_id
            session = make_debug_session(debug_root, waypoint["index"], try_id)
            blackboard["debug_session"] = session
            if session is not None:
                yasmin.YASMIN_LOG_INFO(f"Debug session → {session}")

            if frame is not None:
                emit_stage(
                    blackboard,
                    "capture",
                    frame,
                    ordered,
                    cfg,
                    highlight=chosen,
                    result=det_result,
                    wp=waypoint["index"],
                    try_id=try_id,
                    n=len(ordered),
                    valid=len(valid),
                    chosen_est=f"({est_x:.2f},{est_y:.2f})",
                )

            yasmin.YASMIN_LOG_INFO(
                f"Pre-center ({est_x:.2f}, {est_y:.2f}) "
                f"precision={cfg.pre_center_precision:.2f}m "
                f"timeout={cfg.pre_center_timeout:.1f}s"
            )
            drone.move_to(
                x=est_x,
                y=est_y,
                z=cfg.search_alt,
                reference=MoveReference.TAKEOFF,
                altitude_source=AltitudeSource.VISION,
                method=NavigationMethod.PID,
                precision=cfg.pre_center_precision,
                timeout=cfg.pre_center_timeout,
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
