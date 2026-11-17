from __future__ import annotations

import math
import time
from typing import Optional

import yasmin
from nectar.ai import Detection, Detector
from nectar.control import AltitudeSource, MoveReference, NavigationMethod
from nectar.control.vehicle.drone import VehicleDrone
from nectar.control.vehicle.types import LocalTarget
from nectar.vision import ImageHandler
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from mapping_v3.config import Config
from mapping_v3.custom_types import XY, XYZ, VisitedBase, Waypoint
from mapping_v3.utils.detection_functions import is_duplicate
from mapping_v3.utils.grid import Grid
from mapping_v3.utils.lane_tracker import GroundReference, LaneTracker
from mapping_v3.utils.pose import drone_xy_takeoff
from mapping_v3.utils.vision import pixel_to_takeoff, takeoff_to_world

DETECTION_FOUND = "DETECTION_FOUND"
ALL_COMPLETE = "ALL_COMPLETE"


def _hold(drone: VehicleDrone) -> None:
    drone.move_velocity(0.0, 0.0, 0.0, 0.0)


def read_altitude(drone: VehicleDrone, cfg: Config) -> Optional[float]:
    source = AltitudeSource.LIDAR if cfg.expect_lidar else AltitudeSource.AUTO
    return drone.get_altitude(source)


class SearchContinuous(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[DETECTION_FOUND, ALL_COMPLETE, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        detector: Detector = blackboard.get("detector")
        handler: ImageHandler = blackboard.get("image_handler")
        cfg: Config = blackboard.get("config")
        grid: Grid = blackboard.get("grid")
        takeoff_xyz: XYZ = blackboard.get("takeoff_xyz")
        home: LocalTarget = blackboard.get("nectar_takeoff_pose")
        takeoff_yaw: float = blackboard.get("takeoff_yaw")
        visited: list[VisitedBase] = blackboard.get("visited_bases")

        if len(visited) >= cfg.bases:
            yasmin.YASMIN_LOG_INFO(
                f"Search: visited {len(visited)} bases (max {cfg.bases})"
            )
            return ALL_COMPLETE

        ground: GroundReference = blackboard.get("ground_ref")
        tracker = LaneTracker(drone, cfg, ground)

        candidate: Optional[XY] = None
        candidate_det: Optional[Detection] = None
        streak = 0

        # Segmento atual
        last_pose_time = time.time()
        target: Optional[LocalTarget] = None
        waypoint: Optional[Waypoint] = None
        on_lane = False
        was_on_lane = False
        lane_sign: Optional[float] = None
        deadline = 0.0

        try:
            handler.open()

            while True:
                waypoint = grid.get_waypoint()
                if waypoint is None:
                    _hold(drone)
                    yasmin.YASMIN_LOG_INFO("Search: no more waypoints in grid")
                    return ALL_COMPLETE

                pose = drone_xy_takeoff(drone, takeoff_xyz, takeoff_yaw)
                if pose is None:
                    _hold(drone)
                    if time.time() - last_pose_time > cfg.pose_lost_timeout:
                        yasmin.YASMIN_LOG_ERROR("Search: vision pose lost")
                        return ABORT
                    drone.delay(0.05)
                    continue
                last_pose_time = time.time()

                if target is None:
                    blackboard.set("current_target_waypoint", waypoint)
                    previous: Optional[Waypoint] = blackboard.get("last_waypoint")
                    on_lane = (
                        previous is not None
                        and previous["column"] == waypoint["column"]
                    )
                    target = takeoff_to_world(
                        waypoint["x"], waypoint["y"], cfg.search_alt, home
                    )
                    lane_sign = None
                    if not (on_lane and was_on_lane):
                        tracker.reset()
                    was_on_lane = on_lane
                    dist = math.hypot(waypoint["x"] - pose[0], waypoint["y"] - pose[1])
                    deadline = (
                        time.time()
                        + dist / cfg.search_speed
                        + cfg.waypoint_timeout_margin
                    )
                    yasmin.YASMIN_LOG_INFO(
                        f"Search: {'lane' if on_lane else 'shift'} -> "
                        f"wp[{waypoint['index']:02}] "
                        f"({waypoint['x']:.2f}, {waypoint['y']:.2f})"
                    )

                alt = read_altitude(drone, cfg)
                step = tracker.step(target, alt, fixed_x=on_lane)
                if step is None:
                    continue
                cmd, (dx, dy, _) = step

                if on_lane:
                    if lane_sign is None:
                        lane_sign = math.copysign(1.0, dx)

                    reached = abs(dx) <= cfg.waypoint_tolerance or dx * lane_sign < 0
                else:
                    reached = math.hypot(dx, dy) <= cfg.waypoint_tolerance

                if reached or time.time() > deadline:
                    if not reached:
                        yasmin.YASMIN_LOG_WARN(
                            f"Search: timeout on wp[{waypoint['index']:02}] "
                            f"(dx={dx:+.2f} dy={dy:+.2f}), skipping"
                        )
                    blackboard.set("last_waypoint", waypoint)
                    grid.go_to_next()
                    target = None
                    continue

                drone.move_velocity(*cmd)

                frame = handler.take_photo()  # Detection while flying
                if frame is None or alt is None:
                    continue

                result = detector.detect(frame, conf=cfg.yolo_conf)
                bases = list(result.filter_by_class("base").detections)
                new: list[tuple[Detection, XY]] = []
                for det in bases:
                    est = pixel_to_takeoff(
                        det.center[0], det.center[1], alt, pose, drone.position.yaw, cfg
                    )
                    if not is_duplicate(est, visited, cfg.duplicate_radius):
                        new.append((det, est))

                if new:
                    # candidate = new detection closer to the last or to the drone
                    ref = candidate if candidate is not None else pose
                    det, est = min(
                        new,
                        key=lambda t: math.hypot(t[1][0] - ref[0], t[1][1] - ref[1]),
                    )
                    if (
                        candidate is not None
                        and math.hypot(est[0] - candidate[0], est[1] - candidate[1])
                        <= cfg.duplicate_radius
                    ):
                        streak += 1
                    else:
                        streak = 1
                    candidate, candidate_det = est, det
                else:
                    streak, candidate, candidate_det = 0, None, None

                if streak >= cfg.detect_confirm_frames:
                    _hold(drone)
                    blackboard.set("current_detection", candidate_det)
                    blackboard.set("current_detection_xy", candidate)
                    blackboard.set("resume_point", pose)

                    blackboard.set("return_to_waypoint", False)
                    yasmin.YASMIN_LOG_INFO(
                        f"Search: NEW BASE at ({candidate[0]:.2f}, {candidate[1]:.2f}), "
                        f"resume point ({pose[0]:.2f}, {pose[1]:.2f})"
                    )
                    return DETECTION_FOUND

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Search failed: {e}")
            try:
                _hold(drone)
            except Exception:
                pass
            return ABORT


class ReturnToResume(State):
    """Returns to the point where the base was found."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ALL_COMPLETE, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        visited: list[VisitedBase] = blackboard.get("visited_bases")
        resume: Optional[XY] = blackboard.get("resume_point")
        ground: GroundReference = blackboard.get("ground_ref")

        if len(visited) >= cfg.bases:
            return ALL_COMPLETE
        if resume is None:
            return SUCCEED

        try:
            yasmin.YASMIN_LOG_INFO(
                f"Resume: going back to ({resume[0]:.2f}, {resume[1]:.2f})"
            )
            home: LocalTarget = blackboard.get("nectar_takeoff_pose")
            height = cfg.search_alt
            if ground.offset is not None and home is not None:
                height = cfg.search_alt + ground.offset - home.position.z
            ok = drone.move_to(
                x=resume[0],
                y=resume[1],
                z=height,
                yaw=0.0,  # heading do takeoff
                reference=MoveReference.TAKEOFF,
                altitude_source=AltitudeSource.VISION,
                method=NavigationMethod.PID,
                precision=cfg.resume_precision,
                timeout=cfg.resume_timeout,
            )
            _hold(drone)
            if not ok:
                yasmin.YASMIN_LOG_WARN(
                    "Resume: point not reached precisely, searching from here"
                )
            blackboard.set("resume_point", None)
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Resume failed: {e}")
            return ABORT
