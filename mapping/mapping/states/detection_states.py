from __future__ import annotations

import time
from typing import List, Optional, Tuple

import yasmin
from nectar.ai import Detector
from nectar.control import AltitudeSource, MoveReference
from nectar.control.vehicle.drone import VehicleDrone
from nectar.vision import ImageHandler
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from mapping.config import Config
from mapping.types import DetectionDict, IgnoredBase, VisitedBase, XY, XYZ
from mapping.utils.pose import drone_xy_takeoff
from mapping.utils.debug_frames import emit_stage
from mapping.utils.vision import (
    body_velocity_xy,
    centering_error,
    detections_as_dicts,
    nearest_to_lock,
)


def _ignore_lock(blackboard: Blackboard, lock_xy: XY, reason: str) -> None:
    ignored: List[IgnoredBase] = (
        blackboard["ignored_bases"] if "ignored_bases" in blackboard else []
    )
    entry: IgnoredBase = {
        "x": lock_xy[0],
        "y": lock_xy[1],
        "timestamp": time.time(),
    }
    ignored.append(entry)
    blackboard["ignored_bases"] = ignored
    yasmin.YASMIN_LOG_WARN(
        f"Ignore pad ({lock_xy[0]:.2f}, {lock_xy[1]:.2f}) after center fail "
        f"({reason}) — will not re-detect; not counted as landed "
        f"(ignored={len(ignored)})"
    )


def _servo_altitude(drone: VehicleDrone) -> Optional[float]:
    alt = drone.get_altitude(AltitudeSource.LIDAR)
    if alt is None:
        alt = drone.get_altitude(AltitudeSource.VISION)
    return alt


class CenterOnDetection(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        required = ("drone", "detector", "image_handler", "config")
        if not all(k in blackboard and blackboard[k] is not None for k in required):
            yasmin.YASMIN_LOG_ERROR("Center: missing blackboard resources")
            return ABORT
        if (
            "current_detection" not in blackboard
            or blackboard["current_detection"] is None
        ):
            yasmin.YASMIN_LOG_ERROR("Center: no current_detection")
            return ABORT

        drone: VehicleDrone = blackboard["drone"]
        detector: Detector = blackboard["detector"]
        handler: ImageHandler = blackboard["image_handler"]
        cfg: Config = blackboard["config"]
        detection: DetectionDict = blackboard["current_detection"]
        if "estimated_position" not in detection:
            yasmin.YASMIN_LOG_ERROR("Center: current_detection missing estimated_position")
            return ABORT

        lock_xy: XY = detection["estimated_position"]
        takeoff_xyz: XYZ = blackboard["takeoff_xyz"]
        takeoff_yaw: float = blackboard["takeoff_yaw"]
        max_lock_dist = 2.0 * cfg.duplicate_radius

        try:
            handler.open()
            warmup = max(1, cfg.detect_warmup_frames)
            for i in range(warmup):
                frame = handler.take_photo()
                yasmin.YASMIN_LOG_INFO(
                    f"Center warmup {i + 1}/{warmup}"
                    + (" (no frame)" if frame is None else "")
                )
            yasmin.YASMIN_LOG_INFO(
                f"Center lock=({lock_xy[0]:.2f},{lock_xy[1]:.2f}) "
                f"max_dist={max_lock_dist:.2f}m "
                f"signs=(x={cfg.image_to_body_x_sign:g},y={cfg.image_to_body_y_sign:g})"
            )
            if not self._phase1(
                blackboard,
                drone,
                detector,
                handler,
                cfg,
                lock_xy,
                takeoff_xyz,
                takeoff_yaw,
                max_lock_dist,
            ):
                _ignore_lock(blackboard, lock_xy, "phase1")
                return ABORT
            if not self._phase2(
                blackboard,
                drone,
                detector,
                handler,
                cfg,
                lock_xy,
                takeoff_xyz,
                takeoff_yaw,
                max_lock_dist,
            ):
                _ignore_lock(blackboard, lock_xy, "phase2")
                return ABORT
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Center failed: {e}")
            try:
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
            except Exception:
                pass
            _ignore_lock(blackboard, lock_xy, "exception")
            return ABORT
        finally:
            try:
                handler.close()
            except Exception:
                pass

    def _pick(
        self,
        drone: VehicleDrone,
        detector: Detector,
        handler: ImageHandler,
        cfg: Config,
        lock_xy: XY,
        takeoff_xyz: XYZ,
        takeoff_yaw: float,
        max_lock_dist: float,
        altitude: float,
    ) -> Tuple[
        Optional[DetectionDict],
        Optional[XY],
        List[DetectionDict],
        Optional[object],
        Optional[object],
        float,
    ]:
        frame = handler.take_photo()
        if frame is None:
            return None, None, [], None, None, float("inf")
        result = detector.detect(frame, conf=cfg.yolo_conf)
        dets = detections_as_dicts(result)
        drone_x, drone_y = drone_xy_takeoff(drone, takeoff_xyz, takeoff_yaw)
        det, est, dist = nearest_to_lock(
            dets, drone_x, drone_y, altitude, cfg, lock_xy, max_lock_dist
        )
        return det, est, dets, result, frame, dist

    def _phase1(
        self,
        blackboard: Blackboard,
        drone: VehicleDrone,
        detector: Detector,
        handler: ImageHandler,
        cfg: Config,
        lock_xy: XY,
        takeoff_xyz: XYZ,
        takeoff_yaw: float,
        max_lock_dist: float,
    ) -> bool:
        yasmin.YASMIN_LOG_INFO(
            f"Center phase 1 (hold altitude, "
            f"thresh={cfg.center_threshold_px:.0f}px, "
            f"confirm={cfg.center_confirm_frames}, "
            f"Kp={cfg.centering_p_gain}, "
            f"vel=[{cfg.centering_vel_min:.2f},{cfg.centering_vel_max:.2f}])"
        )
        start = time.time()
        lost = 0
        centered_streak = 0
        last_log = 0.0
        altitude = cfg.search_alt
        locked_s = f"({lock_xy[0]:.2f},{lock_xy[1]:.2f})"

        while time.time() - start < cfg.centering_timeout:
            alt = _servo_altitude(drone)
            if alt is not None and alt > 0.05:
                altitude = alt

            det, est, dets, result, frame, dist = self._pick(
                drone,
                detector,
                handler,
                cfg,
                lock_xy,
                takeoff_xyz,
                takeoff_yaw,
                max_lock_dist,
                altitude,
            )
            if det is None:
                lost += 1
                centered_streak = 0
                if lost > 150:
                    yasmin.YASMIN_LOG_ERROR(
                        f"Lost locked target in phase 1 (last_dist={dist:.2f}m)"
                    )
                    return False
                continue
            lost = 0

            err_x, err_y = centering_error(det, cfg)
            in_thresh = (
                abs(err_x) < cfg.center_threshold_px
                and abs(err_y) < cfg.center_threshold_px
            )

            if in_thresh:
                centered_streak += 1
                vel_x = vel_y = 0.0
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
            else:
                centered_streak = 0
                vel_x, vel_y = body_velocity_xy(err_x, err_y, cfg)
                drone.move_velocity(
                    vel_x, vel_y, 0.0, 0.0, reference=MoveReference.BODY
                )

            if frame is not None:
                emit_stage(
                    blackboard,
                    "center_p1",
                    frame,
                    dets,
                    cfg,
                    highlight=det,
                    result=result,
                    throttle=True,
                    err_x=err_x,
                    err_y=err_y,
                    vel_x=vel_x,
                    vel_y=vel_y,
                    streak=centered_streak,
                    locked=locked_s,
                )

            now = time.time()
            if now - last_log >= cfg.center_log_period:
                last_log = now
                est_s = f"({est[0]:.2f},{est[1]:.2f})" if est else "none"
                yasmin.YASMIN_LOG_INFO(
                    f"Phase 1: locked={locked_s} "
                    f"chosen_est={est_s} n_det={len(dets)} dist={dist:.2f}m "
                    f"error=({err_x:.0f},{err_y:.0f})px "
                    f"vel=({vel_x:.2f},{vel_y:.2f})m/s "
                    f"streak={centered_streak}/{cfg.center_confirm_frames}"
                )

            if centered_streak >= cfg.center_confirm_frames:
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
                yasmin.YASMIN_LOG_INFO(
                    f"Phase 1 centered "
                    f"(error=({err_x:.0f},{err_y:.0f})px, "
                    f"{cfg.center_confirm_frames} consecutive)"
                )
                return True

        drone.move_velocity(0.0, 0.0, 0.0, 0.0)
        yasmin.YASMIN_LOG_ERROR("Phase 1 timeout without center confirm")
        return False

    def _phase2(
        self,
        blackboard: Blackboard,
        drone: VehicleDrone,
        detector: Detector,
        handler: ImageHandler,
        cfg: Config,
        lock_xy: XY,
        takeoff_xyz: XYZ,
        takeoff_yaw: float,
        max_lock_dist: float,
    ) -> bool:
        yasmin.YASMIN_LOG_INFO(
            f"Center phase 2 (descend to {cfg.center_alt}m AGL, "
            f"xy_gate={cfg.center_phase2_threshold_px:.0f}px → "
            f"{cfg.center_threshold_px:.0f}px near ground)"
        )
        start = time.time()
        threshold = cfg.center_phase2_threshold_px
        last_log = 0.0
        locked_s = f"({lock_xy[0]:.2f},{lock_xy[1]:.2f})"

        while time.time() - start < cfg.centering_timeout:
            lidar = _servo_altitude(drone)
            if lidar is None:
                yasmin.YASMIN_LOG_ERROR("No altitude for descent")
                return False

            error_z = lidar - cfg.center_alt
            if lidar < cfg.center_alt + 0.40:
                threshold = cfg.center_threshold_px

            if abs(error_z) < cfg.altitude_tolerance:
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
                drone.delay(1.5)
                yasmin.YASMIN_LOG_INFO(
                    f"Landing altitude reached (lidar={lidar:.2f}m)"
                )
                return True

            det, est, dets, result, frame, dist = self._pick(
                drone,
                detector,
                handler,
                cfg,
                lock_xy,
                takeoff_xyz,
                takeoff_yaw,
                max_lock_dist,
                lidar,
            )

            vel_x = vel_y = 0.0
            err_x = err_y = 0.0
            if det is not None:
                err_x, err_y = centering_error(det, cfg)
                raw_vx, raw_vy = body_velocity_xy(err_x, err_y, cfg, gain_scale=0.7)
                if abs(err_y) > threshold:
                    vel_x = raw_vx
                if abs(err_x) > threshold:
                    vel_y = raw_vy

            vel_z = -cfg.descend_kp * error_z
            mag = max(cfg.descend_vel_min, min(cfg.descend_vel_max, abs(vel_z)))
            vel_z = -mag if error_z > 0 else mag
            drone.move_velocity(vel_x, vel_y, vel_z, 0.0, reference=MoveReference.BODY)

            if frame is not None:
                emit_stage(
                    blackboard,
                    "center_p2",
                    frame,
                    dets,
                    cfg,
                    highlight=det,
                    result=result,
                    throttle=True,
                    err_x=err_x,
                    err_y=err_y,
                    vel_x=vel_x,
                    vel_y=vel_y,
                    vel_z=vel_z,
                    lidar=lidar,
                    gate_px=threshold,
                    locked=locked_s,
                )

            now = time.time()
            if now - last_log >= cfg.center_log_period:
                last_log = now
                est_s = f"({est[0]:.2f},{est[1]:.2f})" if est else "none"
                yasmin.YASMIN_LOG_INFO(
                    f"Phase 2: lidar={lidar:.2f}m target={cfg.center_alt:.2f}m "
                    f"locked={locked_s} "
                    f"chosen_est={est_s} n_det={len(dets)} "
                    f"vel=({vel_x:.2f},{vel_y:.2f},{vel_z:.2f})m/s "
                    f"error=({err_x:.0f},{err_y:.0f})px gate={threshold:.0f}px"
                )

        drone.move_velocity(0.0, 0.0, 0.0, 0.0)
        yasmin.YASMIN_LOG_ERROR("Phase 2 timeout before landing altitude")
        return False


class LandAndWait(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        if "drone" not in blackboard or blackboard["drone"] is None:
            yasmin.YASMIN_LOG_ERROR("Land: drone missing on blackboard")
            return ABORT

        drone: VehicleDrone = blackboard["drone"]
        cfg: Config = blackboard["config"]
        takeoff_xyz: XYZ = blackboard["takeoff_xyz"]
        takeoff_yaw: float = blackboard["takeoff_yaw"]

        try:
            yasmin.YASMIN_LOG_INFO("Landing")
            if not drone.land():
                return ABORT
            drone.delay(8.0)

            xy: XY = drone_xy_takeoff(drone, takeoff_xyz, takeoff_yaw)
            landing: VisitedBase = {
                "x": xy[0],
                "y": xy[1],
                "z": float(drone.position.position.z),
                "timestamp": time.time(),
            }
            visited: List[VisitedBase] = blackboard["visited_bases"]
            visited.append(landing)
            blackboard["visited_bases"] = visited

            max_bases: int = blackboard["max_bases_to_visit"]
            yasmin.YASMIN_LOG_INFO(
                f"Landed base {len(visited)}/{max_bases} "
                f"at ({xy[0]:.2f}, {xy[1]:.2f})"
            )
            drone.delay(cfg.land_wait_time)
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Land failed: {e}")
            return ABORT
