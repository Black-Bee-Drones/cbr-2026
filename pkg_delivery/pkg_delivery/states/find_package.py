"""FIND_PACKAGE: continuous backwards lane over the Phase 4 roof (mapping_v2 Search).

On the lane the body velocity along the lane (vx or vy, from map_yaw_deg) is
fixed at ±map_speed and the other axes, Z and yaw follow nectar's
navigation PID (LaneTracker). YOLO runs on every frame through the camera
callback; a package is accepted after `detect_confirm_frames` consecutive
frames within `detect_confirm_radius`. The drone then stops, stores the
current position as the resume point and goes to PICKUP_PACKAGE. After a
delivery it comes back here, flies to the resume point and keeps searching.
"""

from __future__ import annotations

import math
import time
from traceback import format_exc
from typing import Optional

from nectar.control import MoveReference
from nectar.control.vehicle.drone import VehicleDrone
from nectar.control.vehicle.types import LocalTarget
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL

from pkg_delivery.config import Config
from pkg_delivery.navigation.common import bb_get, hold
from pkg_delivery.navigation.frames import current_pose, takeoff_target
from pkg_delivery.navigation.lane_tracker import LaneTracker, lane_body_axis

PACKAGE_FOUND = "package_found"
LANE_END = "lane_end"

Point3D = tuple[float, float, float]


class FindPackage(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[PACKAGE_FOUND, LANE_END, ABORT, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        camera: ImageHandler = blackboard.get("camera")
        cfg: Config = blackboard.get("config")
        home: LocalTarget = blackboard.get("takeoff_pose")
        handled: list[Point3D] = blackboard.get("handled_packages")
        resume: Optional[tuple[float, float]] = blackboard.get("resume_point")

        log = bb_get(blackboard, "detection_logger")
        if log is not None:
            log.start("find_package")
        try:
            if not self._position(drone, cfg, resume):
                return ABORT
            blackboard.set("resume_point", None)
            return self._search(blackboard, drone, camera, cfg, home, handled)

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            hold(drone)
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"[FIND_PACKAGE] failed:\n{format_exc()}")
            try:
                hold(drone)
            except Exception:
                ...
            return ABORT

        finally:
            blackboard.set("active_detector", "none")
            if log is not None:
                log.end()

    @staticmethod
    def _position(
        drone: VehicleDrone, cfg: Config, resume: Optional[tuple[float, float]]
    ) -> bool:
        """Climb to the mapping altitude, then go to the lane start or resume point."""
        YASMIN_LOG_INFO(f"[FIND_PACKAGE] Climbing to {cfg.map_altitude} m")
        if not drone.move_to(z=cfg.map_altitude, reference=MoveReference.TAKEOFF):
            YASMIN_LOG_ERROR("[FIND_PACKAGE] Failed to reach the mapping altitude")
            return False

        if not drone.move_to(
            z=cfg.map_altitude, yaw=cfg.map_yaw_deg, reference=MoveReference.TAKEOFF
        ):
            YASMIN_LOG_ERROR("[FIND_PACKAGE] Failed to reach the mapping altitude")
            return False

        if resume is None:
            YASMIN_LOG_INFO("[FIND_PACKAGE] Moving to takeoff x=0 (lane start)")
            ok = drone.move_to(
                x=cfg.map_lane_x,
                z=cfg.map_altitude,
                yaw=cfg.map_yaw_deg,
                reference=MoveReference.TAKEOFF,
            )
            if not ok:
                YASMIN_LOG_ERROR("[FIND_PACKAGE] Failed to reach the lane start")
                return False
        else:
            YASMIN_LOG_INFO(
                f"[FIND_PACKAGE] Resuming at ({resume[0]:.2f}, {resume[1]:.2f})"
            )
            ok = drone.move_to(
                x=resume[0],
                y=resume[1],
                z=cfg.map_altitude,
                yaw=cfg.map_yaw_deg,
                reference=MoveReference.TAKEOFF,
                precision=cfg.resume_precision,
                timeout=cfg.resume_timeout,
            )
            if not ok:
                YASMIN_LOG_WARN(
                    "[FIND_PACKAGE] Resume point not reached precisely, searching from here"
                )
        hold(drone)
        return True

    @staticmethod
    def _search(
        blackboard: Blackboard,
        drone: VehicleDrone,
        camera: ImageHandler,
        cfg: Config,
        home: LocalTarget,
        handled: list[Point3D],
    ) -> str:
        lane_end_y = cfg.takeoff_offset_y + cfg.map_lane_length
        target = takeoff_target(
            cfg.map_lane_x, lane_end_y, cfg.map_altitude, cfg.map_yaw_deg, home
        )

        pose = current_pose(drone, home)
        if pose is None:
            YASMIN_LOG_ERROR("[FIND_PACKAGE] No vision pose")
            return ABORT
        distance = abs(lane_end_y - pose.y)
        deadline = (
            time.monotonic() + distance / cfg.map_speed + cfg.map_lane_timeout_margin
        )
        # Lane runs along takeoff y; progress is measured there (yaw-independent).
        lane_sign = math.copysign(1.0, lane_end_y - pose.y)
        fixed_axis = lane_body_axis(0.0, lane_sign, cfg.map_yaw_deg)
        YASMIN_LOG_INFO(
            f"[FIND_PACKAGE] Lane from y={pose.y:.2f} to y={lane_end_y:.2f} "
            f"({distance:.2f} m) at {cfg.map_speed} m/s, fixed body v{fixed_axis}"
        )

        blackboard.set("active_surface_height", cfg.map_package_surface_height_m)
        blackboard.set("active_detector", "package")

        log = bb_get(blackboard, "detection_logger")
        tracker = LaneTracker(drone, cfg.map_speed, cfg.map_waypoint_tolerance)
        candidate: Optional[Point3D] = None
        streak = 0
        last_pose_time = time.monotonic()
        last_log = 0.0

        while True:
            pose = current_pose(drone, home)
            if pose is None:
                hold(drone)
                if time.monotonic() - last_pose_time > cfg.pose_lost_timeout:
                    YASMIN_LOG_ERROR("[FIND_PACKAGE] Vision pose lost")
                    return ABORT
                drone.delay(0.05)
                continue
            last_pose_time = time.monotonic()

            step = tracker.step(target, fixed_axis=fixed_axis)
            if step is None:
                continue
            cmd, _ = step
            # Remaining lane distance in the takeoff frame (+ = still ahead).
            dx = (lane_end_y - pose.y) * lane_sign
            # Fixed speed never slows down: also accept having passed the end.
            reached = dx <= cfg.map_waypoint_tolerance
            if reached or time.monotonic() > deadline:
                hold(drone)
                if reached:
                    YASMIN_LOG_INFO("[FIND_PACKAGE] Lane end reached")
                else:
                    YASMIN_LOG_WARN(f"[FIND_PACKAGE] Lane timeout (dx={dx:+.2f})")
                return LANE_END

            drone.move_velocity(*cmd)

            data = camera.take_photo(wait_for_new=True)
            objects = data.get("pkg_result") if isinstance(data, dict) else None
            # Only confident hits start or extend a candidate; yolo_conf may
            # be lower so the approach can keep tracking close up.
            hits = [
                (det, est)
                for det, est in (objects or [])
                if getattr(det, "confidence", 1.0) >= cfg.search_conf
                # Kits are on the maze roof along the lane (takeoff x = 0).
                and abs(est[0]) <= cfg.search_corridor_half_width
                and not any(
                    math.hypot(est[0] - h[0], est[1] - h[1]) <= cfg.duplicate_radius
                    for h in handled
                )
            ]
            new = [est for _, est in hits]

            if new:
                ref = candidate if candidate is not None else (pose.x, pose.y)
                est = min(new, key=lambda e: math.hypot(e[0] - ref[0], e[1] - ref[1]))
                if (
                    candidate is not None
                    and math.hypot(est[0] - candidate[0], est[1] - candidate[1])
                    <= cfg.detect_confirm_radius
                ):
                    streak += 1
                else:
                    streak = 1
                candidate = est
            else:
                streak, candidate = 0, None

            if log is not None:
                FindPackage._log_frame(
                    log, data, pose, cmd, dx, objects, hits, candidate, streak
                )

            now = time.monotonic()
            if now - last_log >= 1.0:
                last_log = now
                YASMIN_LOG_INFO(
                    f"[FIND_PACKAGE] pose ({pose.x:+.2f}, {pose.y:+.2f}, {pose.z:.2f}) "
                    f"yaw {math.degrees(pose.yaw):+.0f} | new {len(new)} streak {streak}"
                )

            if streak >= cfg.detect_confirm_frames and candidate is not None:
                hold(drone)
                package = (candidate[0], candidate[1], candidate[2])
                handled.append(package)
                blackboard.set("handled_packages", handled)
                blackboard.set("target_package", package)
                blackboard.set("resume_point", (pose.x, pose.y))
                YASMIN_LOG_INFO(
                    f"[FIND_PACKAGE] PACKAGE at ({package[0]:.2f}, {package[1]:.2f}, "
                    f"{package[2]:.2f}), resume point ({pose.x:.2f}, {pose.y:.2f})"
                )
                return PACKAGE_FOUND

    @staticmethod
    def _log_frame(log, data, pose, cmd, dx, objects, hits, candidate, streak) -> None:
        """One CSV row per lane frame; det-*.jpg when a search hit is present."""
        vx, vy, vz, vyaw = cmd
        row = {
            "pose_x": pose.x,
            "pose_y": pose.y,
            "pose_z": pose.z,
            "pose_yaw_deg": math.degrees(pose.yaw),
            "n_det": len(objects or []),
            "detected": int(bool(hits)),
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "vyaw": vyaw,
            "streak": streak,
            "lane_dx": dx,
        }
        frame = data.get("frame") if isinstance(data, dict) else None
        if not hits:
            # Best sub-threshold detection still shows up in the CSV.
            if objects:
                row["conf"] = max(getattr(d, "confidence", 0.0) for d, _ in objects)
            log.log(row, raw=frame)
            return
        ref = candidate if candidate is not None else (pose.x, pose.y)
        det, est = min(
            hits, key=lambda h: math.hypot(h[1][0] - ref[0], h[1][1] - ref[1])
        )
        conf = getattr(det, "confidence", None)
        row.update(
            {
                "conf": conf,
                "target_x": est[0],
                "target_y": est[1],
            }
        )
        log.log(
            row,
            raw=frame,
            annotated=data.get("annotated"),
            target_px=getattr(det, "center", None),
            lines=[
                f"hit ({est[0]:+.2f}, {est[1]:+.2f}) conf {conf or float('nan'):.2f}",
                f"streak {streak}  lane dx {dx:+.2f} m",
                f"cmd vx {vx:+.2f} vy {vy:+.2f} vz {vz:+.2f} vyaw {vyaw:+.2f}",
            ],
        )
