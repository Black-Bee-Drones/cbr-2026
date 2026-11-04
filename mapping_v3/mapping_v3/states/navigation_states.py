from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Optional

import yasmin
from nectar.ai import Detection, DetectionResult, Detector
from nectar.control import AltitudeSource, MoveReference, NavigationMethod
from nectar.control.vehicle.drone import VehicleDrone
from nectar.vision import ImageHandler
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from mapping_v3.config import Config
from mapping_v3.custom_types import XY, XYZ, VisitedBase, Waypoint
from mapping_v3.utils.grid import Grid
from mapping_v3.utils.pose import drone_xy_takeoff
from mapping_v3.utils.detection_functions import is_duplicate, detection_to_takeoff, confirm_detections


class NavigateToWaypoint(State):
    """
    Navigates through the waypoints of the grid, following the lawnmowing
    path for the arena.
    """
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, "ALL_COMPLETE", ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        grid: Grid = blackboard.get("grid")
        cfg: Config = blackboard.get("config")
        visited: list[VisitedBase] = blackboard.get("visited_bases")

        if len(visited) >= cfg.bases:
            yasmin.YASMIN_LOG_INFO(
                f"Navigate: visited {len(visited)} bases (max {cfg.bases})"
            )
            return "ALL_COMPLETE"

        is_returning: bool = blackboard["return_to_waypoint"]
        target: Optional[Waypoint] = None
        if is_returning:
            target = blackboard.get("current_target_waypoint")
            blackboard.set("return_to_waypoint", False)
            if target is not None:
                yasmin.YASMIN_LOG_INFO(
                    f"Navigate: returning to wp #{target['index']} for extra bases"
                )
        else:
            target = grid.get_waypoint()
            if target is None:
                yasmin.YASMIN_LOG_INFO("Navigate: no more waypoints in grid")
                return "ALL_COMPLETE"
            blackboard.set("current_target_waypoint", target)

        try:
            ok: bool = False
            if target is not None:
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
    """
    Runs the detection model to detect any available bases to land,
    excludes the takeoff base and the already visited ones.

    If there are more than 2 bases the state saves the position to revisit it
    after the takeoff from one of the bases.
    """
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, "DETECTION_FOUND", ABORT])

    def execute(self, blackboard: Blackboard) -> str:

        drone: VehicleDrone = blackboard.get("drone")
        detector: Detector = blackboard.get("detector")
        handler: ImageHandler = blackboard.get("image_handler")
        cfg: Config = blackboard.get("config")
        waypoint: Waypoint = blackboard.get("current_target_waypoint")
        takeoff_xyz: XYZ = blackboard.get("takeoff_xyz")
        takeoff_yaw: float = blackboard.get("takeoff_yaw")
        visited: list[VisitedBase] = blackboard.get("visited_bases")

        try:
            handler.open()
            detections, frame, det_result = confirm_detections(handler, detector, cfg)

            if detections is None:
                return SUCCEED

            drone_x, drone_y = drone_xy_takeoff(drone, takeoff_xyz, takeoff_yaw)
            altitude: Optional[float] = drone.get_altitude(AltitudeSource.LIDAR)

            if altitude is None:
                yasmin.YASMIN_LOG_ERROR("LIDAR: Could not get altitude, using .cfg")
                altitude = cfg.search_alt

            moving_forward: bool = waypoint["column"] % 2  # Coluna do waypoint anterior
            ordered = sorted(
                detections,
                key=lambda d: (
                    -d.center[1] if moving_forward else d.center[1],
                    -d.center[0],
                ),
            )

            valid = []  # Detection object and its estimate position
            for det in ordered:
                est = detection_to_takeoff(det, drone_x, drone_y, altitude, cfg)
                if is_duplicate(est, visited, cfg.duplicate_radius):
                    continue
                valid.append((det, est))
                yasmin.YASMIN_LOG_INFO(
                    f"[wp={waypoint['index']}] VALID BASE #{len(valid)}: est_pos=({est[0]:.2f}, {est[1]:.2f}) "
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

            chosen: Detection
            est_x: float
            est_y: float

            chosen, (est_x, est_y) = valid[0]
            blackboard.set("current_detection", chosen)
            blackboard.set("current_detection_xy", (est_x, est_y))  # NEW: world anchor for CenterOnDetection
            blackboard.set("return_to_waypoint", len(valid) > 1)
            yasmin.YASMIN_LOG_INFO(
                f"CaptureAndDetect: DETECTION FOUND! Current detection: est=({est_x}, {est_y})"
            )

            return "DETECTION_FOUND"

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"CaptureAndDetect failed: {e}")
            return ABORT
