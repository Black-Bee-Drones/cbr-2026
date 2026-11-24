import math
import time

import numpy as np
import yasmin
from nectar.ai import DetectionResult, Detector
from nectar.control import AltitudeSource, MavlinkDrone, PIDController
from nectar.control.vehicle.types import LocalPose
from nectar.vision import ImageHandler
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from mapping_v3 import FrameSaver
from mapping_v3.config import Config
from mapping_v3.custom_types import XY, VisitedBase
from mapping_v3.utils.detection_functions import (
    pixel_to_takeoff_frame,
    ppm,
    draw_telemetry_overlay,
    is_duplicate,
    detection_to_takeoff,
)


class CenterOnDetection(State):
    """
    Drone descends while centering on the base that was first
    marked on the CaptureAndDetect state.
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])
        self._saver: FrameSaver | None = None
        self._anchor: XY | None = None

    def execute(self, blackboard: Blackboard) -> str:
        drone: MavlinkDrone = blackboard.get("drone")
        detector: Detector = blackboard.get("detector")
        handler: ImageHandler = blackboard.get("image_handler")
        cfg: Config = blackboard.get("config")
        detection = blackboard.get("current_detection")  # NOTE: fix typehint later

        self.pid_x: PIDController
        self.pid_y: PIDController
        self.pid_x, self.pid_y = blackboard.get("pid_controller")

        try:
            self.pid_x.reset()
            self.pid_y.reset()

            self._anchor = blackboard.get("current_detection_xy")

            handler.open()
            if cfg.save_debug_frames:
                self._saver = FrameSaver(cfg.saved_frames_dir)
                self._saver.start()
            warmup = cfg.detect_warmup_frames
            for i in range(warmup):  # Takes the warmup frames
                frame = handler.take_photo()
                yasmin.YASMIN_LOG_INFO(
                    f"Center warmup {i + 1}/{warmup}"
                    + (" (no frame)" if frame is None else "")
                )

            if not self._phase1(blackboard, drone, detector, handler, cfg):
                return ABORT

            self.pid_x.reset()
            self.pid_y.reset()

            if not self._phase2(blackboard, drone, detector, handler, cfg):
                return ABORT

            return SUCCEED  # Ending of CenterOnDetection

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Center failed: {e}")
            try:
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
            except Exception:
                pass
            return ABORT
        finally:
            self._anchor = None
            if self._saver is not None:
                self._saver.stop()
                self._saver = None

    def _pick(
        self,
        blackboard: Blackboard,
        drone: MavlinkDrone,
        cfg: Config,
        result: DetectionResult,
    ) -> tuple:  # Returns a tuple of x and y of the closest detection
        visited = blackboard.get("visited_bases")
        alt = drone.get_altitude(source=AltitudeSource.LIDAR)
        drone_x, drone_y = drone.position.position.x, drone.position.position.y

        best = None
        best_est = None
        best_dist = float("inf")  # Infinite number

        for base in result.filter_by_class("base"):
            est = detection_to_takeoff(base, drone_x, drone_y, alt, cfg)
            if is_duplicate(est, visited, cfg.duplicate_radius):
                yasmin.YASMIN_LOG_INFO(
                    f"Ignoring base at ({est[0]:.2f}, {est[1]:.2f}): already visited/takeoff"
                )
                continue

            if self._anchor is not None:
                dist = math.hypot(est[0] - self._anchor[0], est[1] - self._anchor[1])
                if dist > cfg.duplicate_radius:
                    continue
            else:
                dist = math.hypot(
                    base.center[0] - cfg.image_center_x,
                    base.center[1] - cfg.image_center_y,
                )

            if dist < best_dist:
                best_dist = dist
                best = base.center
                best_est = est

        if best_est is not None:
            self._anchor = best_est

        return best

    def _phase1(
        self,
        blackboard: Blackboard,
        drone: MavlinkDrone,
        detector: Detector,
        handler: ImageHandler,
        cfg: Config,
    ) -> bool:
        yasmin.YASMIN_LOG_INFO(
            f"Center phase 1 (hold altitude), "
            f"thresh={cfg.center_threshold_px:.0f}px, "
            f"confirm={cfg.center_confirm_frames}"
        )
        start = time.time()
        lost = 0
        centered_streak = 0
        altitude = cfg.search_alt

        while time.time() - start < cfg.centering_timeout:
            alt = drone.get_altitude()
            frame = handler.take_photo()
            result = detector.detect(frame)

            h, w = cfg.camera_height, cfg.camera_width
            target = self._pick(blackboard, drone, cfg, result)
            if target is None:
                lost += 1
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
                if lost > cfg.max_lost_frames:
                    yasmin.YASMIN_LOG_ERROR("No valid base in view")
                    return False
                continue
            lost = 0
            target_x, target_y = target

            erro_x_pixel = target_x - w // 2
            erro_y_pixel = target_y - h // 2

            erro_x = (
                (erro_x_pixel / ppm(alt, cfg.camera_fov_h, cfg.camera_width))
                + cfg.image_offset_x
                # offset because the camera is not centered in the drone
            )

            erro_y = erro_y_pixel / ppm(alt, cfg.camera_fov_v, cfg.camera_height)

            output_y = self.pid_y.update(erro_x)
            output_x = self.pid_x.update(erro_y)
            output_z = 0.0

            self._save_detection(
                frame,
                result,
                detector,
                {
                    "phase": 1,
                    "alt": alt,
                    "target_x": target_x,
                    "target_y": target_y,
                    "err_x_px": erro_x_pixel,
                    "err_y_px": erro_y_pixel,
                    "err_x_m": erro_x,
                    "err_y_m": erro_y,
                    "out_x": output_x,
                    "out_y": output_y,
                    "out_z": output_z,
                },
            )

            yasmin.YASMIN_LOG_INFO(
                f"Detection at: error_x={erro_x:.2f},"
                f"error_x_px={erro_x_pixel:.2f}, error_y={erro_y:.2f},"
                f"error_y_px={erro_y_pixel:.2f} output_x={output_x:.2f},"
                f"output_y={output_y:.2f}, drone_h={drone.get_altitude()}"
            )

            drone.move_velocity(vx=output_x, vy=output_y, vz=output_z, vyaw=0.0)

            if (
                abs(erro_x) <= cfg.center_threshold
                and abs(erro_y) <= cfg.center_threshold
            ):
                yasmin.YASMIN_LOG_INFO("Phase 1 successfull, changing into phase 2...")
                drone.delay(0.8)
                return True

        drone.move_velocity(0.0, 0.0, 0.0, 0.0)
        yasmin.YASMIN_LOG_ERROR("TIMEOUT for phase 1...")
        return False

    def _phase2(
        self,
        blackboard: Blackboard,
        drone: MavlinkDrone,
        detector: Detector,
        handler: ImageHandler,
        cfg: Config,
    ) -> bool:
        yasmin.YASMIN_LOG_INFO(f"Center Phase 2 Threshold: {cfg.center_threshold} ->")

        start = time.time()

        output_x, output_y, output_z = 0.0, 0.0, 0.0

        while time.time() - start < cfg.precision_landing_timeout:
            alt = drone.get_altitude()
            frame = handler.take_photo()
            result = detector.detect(frame)

            if (
                len(result) == 0 and alt > cfg.landing_altitude
            ):  # NOTE: When the drone loses detection (Melhorar aq)
                yasmin.YASMIN_LOG_ERROR("LOST DETECTION IN PHASE 1...")
                drone.move_velocity(
                    vx=output_x,
                    vy=output_y,
                    vz=output_z,
                    vyaw=0.0,
                    # Should continue to the direction of the base
                )
                continue

            h, w = cfg.camera_height, cfg.camera_width
            target = self._pick(blackboard, drone, cfg, result)
            if target is None:
                lost += 1
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
                if lost > cfg.max_lost_frames:
                    yasmin.YASMIN_LOG_ERROR("No valid base in view")
                    return False
                continue
            lost = 0
            target_x, target_y = target

            erro_x_pixel = target_x - w // 2
            erro_y_pixel = target_y - h // 2

            erro_x = (
                erro_x_pixel / ppm(alt, cfg.camera_fov_h, cfg.camera_width)
            ) + cfg.image_offset_x
            erro_y = erro_y_pixel / ppm(alt, cfg.camera_fov_v, cfg.camera_height)
            erro_z = drone.get_altitude() - cfg.landing_altitude

            output_y = self.pid_y.update(erro_x)
            output_x = self.pid_x.update(erro_y)
            output_z = (
                -0.3
                if (
                    abs(erro_x) <= cfg.center_threshold
                    and abs(erro_y) <= cfg.center_threshold
                    and erro_z >= 0
                )
                else 0.0
            )

            self._save_detection(
                frame,
                result,
                detector,
                {
                    "phase": 2,
                    "alt": alt,
                    "target_x": target_x,
                    "target_y": target_y,
                    "err_x_px": erro_x_pixel,
                    "err_y_px": erro_y_pixel,
                    "err_x_m": erro_x,
                    "err_y_m": erro_y,
                    "out_x": output_x,
                    "out_y": output_y,
                    "out_z": output_z,
                },
            )

            yasmin.YASMIN_LOG_INFO(
                f"Detection at: error_x={erro_x:.2f},"
                f"error_x_px={erro_x_pixel:.2f}, error_y={erro_y:.2f},"
                f"error_y_px={erro_y_pixel:.2f} output_x={output_x:.2f},"
                f"output_y={output_y:.2f}, drone_h={drone.get_altitude()}"
            )

            drone.move_velocity(vx=output_x, vy=output_y, vz=output_z, vyaw=0.0)

            if alt <= cfg.landing_altitude:
                yasmin.YASMIN_LOG_INFO("Phase 2 Successfull!")
                blackboard.set("current_detection", None)
                blackboard.set("current_detection_xy", None)
                return True

        drone.move_velocity(0.0, 0.0, 0.0, 0.0)
        return False

    def _save_detection(
        self,
        frame: np.ndarray,
        result: DetectionResult,
        detector: Detector,
        telemetry: dict,
    ) -> None:
        if self._saver is None or not self._saver.due():
            return
        self._saver.save("base_raw", "raw", frame)
        telemetry["found"] = len(list(result.filter_by_class("base"))) > 0
        annotated = draw_telemetry_overlay(
            detector.draw_detections(frame, result), telemetry
        )
        self._saver.save("base_annotated", "annotated", annotated)


class LandAndWait(State):
    """
    Lands and saves the position as a visited base, such as in which waypoint
    it was spotted.
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def _save_position(self, bases: list[VisitedBase]) -> list[dict[str, float]]:
        waypoints = []
        for base in bases:
            waypoints.append({"x": base["x"], "y": base["y"], "z": base["z"]})

        return waypoints

    def execute(self, blackboard: Blackboard) -> str:
        drone: MavlinkDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")

        try:
            yasmin.YASMIN_LOG_INFO("Landing...")
            if not drone.land():
                return ABORT
            drone.delay(6.0)

            position = drone.position
            if not isinstance(position, LocalPose):
                return ABORT
            drone_x = position.position.x
            drone_y = position.position.y
            altitude = drone.get_altitude(source=AltitudeSource.VISION)
            yaw = position.yaw
            drone_pose = (drone_x, drone_y)

            assert altitude is not None
            x, y = pixel_to_takeoff_frame(altitude, drone_pose, yaw, cfg)

            landing: VisitedBase = {
                "x": x,
                "y": y,
                "z": altitude,
                "timestamp": time.time(),
            }

            visited = blackboard.get("visited_bases")
            visited.append(landing)
            blackboard.set("visited_bases", visited)

            blackboard.set("base_positions", self._save_position(visited))
            max_bases: int = blackboard.get("max_bases_to_visit")

            landed_style = "\033[1;34m"
            reset = "\033[0;0m"

            yasmin.YASMIN_LOG_INFO(
                landed_style
                + f"Landed base {len(visited)}/{max_bases} at ({x:.2f}, {y:.2f})"
                + reset
            )
            drone.delay(cfg.land_wait_time)  # NOTE: Can change this later
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Land failed: {e}")
            return ABORT
