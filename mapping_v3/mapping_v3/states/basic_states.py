from __future__ import annotations

import time
import math
from pathlib import Path
from typing import Optional

import numpy as np
import yasmin
from ament_index_python.packages import get_package_share_directory
from nectar.ai import Detector
from nectar.control import (
    DroneFactory,
    MavlinkConfig,
    MavrosConfig,
    PIDController,
    PoseSource,
    VehicleDrone,
)
from nectar.control.vehicle.types import LocalPose, LocalTarget, Vec3
from nectar.control import MavlinkDrone, AltitudeSource
from nectar.ai import DetectionResult
from nectar.vision import C920Config, ImageHandler, ROSConfig
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from mapping_v3 import FrameSaver
from mapping_v3.config import Config
from mapping_v3.custom_types import XY, XYZ, VisitedBase
from mapping_v3.utils.grid import Grid
from mapping_v3.utils.detection_functions import (
    detection_to_takeoff, is_duplicate, ppm
)


def _capture_nectar_takeoff(drone: VehicleDrone) -> Optional[LocalTarget]:
    tp = getattr(drone, "_takeoff_position", None)
    if not isinstance(tp, LocalTarget):
        return None
    return LocalTarget(
        position=Vec3(tp.position.x, tp.position.y, tp.position.z),
        yaw=tp.yaw,
    )


def _resolve_model(cfg: Config) -> str:
    share = Path(get_package_share_directory("mapping")) / "models" / "best.pt"
    if share.is_file():
        return str(share)
    return cfg.model_source


def _make_drone(cfg: Config) -> VehicleDrone:
    if cfg.drone_type == "mavlink":
        drone_cfg = MavlinkConfig(
            pose_source=PoseSource.VISION,
            connection_string=cfg.connection_string,
            expect_lidar=cfg.expect_lidar,
            start_driver=False,
            vision_pose_topic=cfg.vision_pose_topic,
        )
    elif cfg.drone_type == "mavros":
        drone_cfg = MavrosConfig(
            pose_source=PoseSource.VISION,
            connection_string=cfg.connection_string,
            expect_lidar=cfg.expect_lidar,
            start_driver=False,
        )
    else:
        raise ValueError(f"Unknown drone_type: {cfg.drone_type}")
    drone = DroneFactory.create(cfg.drone_type, drone_cfg)
    if not isinstance(drone, VehicleDrone):
        raise TypeError(
            f"Expected VehicleDrone for drone_type={cfg.drone_type!r}, "
            f"got {type(drone).__name__}"
        )
    return drone


def _make_camera(cfg: Config) -> ImageHandler:
    if cfg.image_source.startswith("/"):
        return ImageHandler(
            cfg.image_source,
            config=ROSConfig(topic=cfg.image_source),
        )
    if cfg.image_source == "c920":
        return ImageHandler(
            "c920",
            config=C920Config(  # NOTE: Confirm
                name="down_camera",
                profile=0,
            ),
        )
    return ImageHandler(cfg.image_source)


def _make_controller(cfg: Config) -> tuple[PIDController, PIDController]:
    controler_p_xy = cfg.controler_p_xy
    controler_i_xy = cfg.controler_i_xy
    controler_d_xy = cfg.controler_d_xy
    controler_output_limits_xy = cfg.controler_output_limits_xy
    controler_integral_limits = cfg.controler_integral_limits

    pid_x = PIDController(
        kp=controler_p_xy,
        ki=controler_i_xy,
        kd=controler_d_xy,
        output_limits=controler_output_limits_xy,
        integral_limits=controler_integral_limits,
    )

    pid_y = PIDController(
        kp=controler_p_xy,
        ki=controler_i_xy,
        kd=controler_d_xy,
        output_limits=controler_output_limits_xy,
        integral_limits=controler_integral_limits,
    )

    return pid_x, pid_y


class Initialize(State):
    """
    State machine node responsible for system initialization.
    """

    def __init__(self, config: Config) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])
        self.config: Config = config

    def execute(self, blackboard: Blackboard) -> str:
        cfg: Config = self.config
        try:
            blackboard.set("config", cfg)
            blackboard.set("drone", _make_drone(cfg))
            blackboard.set("image_handler", _make_camera(cfg))
            blackboard.set("pid_controller", _make_controller(cfg))
            detector = Detector(
                model_source=_resolve_model(cfg),  # NOTE: attention here
                confidence_threshold=cfg.yolo_conf,
            )
            detector.load()
            detector.detect(
                np.zeros((cfg.yolo_imgsz, cfg.yolo_imgsz, 3), dtype=np.uint8)
            )
            blackboard.set("detector", detector)

            empty_visits: list[VisitedBase] = []
            blackboard.set("current_target_waypoint", None)
            blackboard.set("current_detection", None)
            blackboard.set("current_detection_xy", (0, 0))
            blackboard.set("return_to_waypoint", False)
            blackboard.set("grid", None)
            blackboard.set("takeoff_xyz", None)
            blackboard.set("takeoff_yaw", None)
            # Home TAKEOFF origin; restored after re-takeoff (takeoff() re-stamps).
            blackboard.set("nectar_takeoff_pose", None)
            blackboard.set("visited_bases", empty_visits)
            blackboard.set("max_bases_to_visit", cfg.bases)
            home: VisitedBase = {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "timestamp": time.time(),
            }
            blackboard.set("visited_bases", [home])

            yasmin.YASMIN_LOG_INFO(f"Initialized: search_alt={cfg.search_alt}")
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Initialize failed: {e}")
            return ABORT


class Takeoff(State):
    """
    Manages the physical takeoff and prepares the navigation grid.

    Captures the drone's takeoff origin and saves it to the blackboard
    (`nectar_takeoff_pose`). In a re-takeoff scenario, restores it
    to keep the coordinate consistent.

    Generates the search `Grid` instance on the blackboard, locking in
    the current XYZ position and Yaw as the starting reference.
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        try:
            input("mestre solis sabe das coisas (enter pra dar takeoff) ")
            ok = drone.takeoff(
                altitude=cfg.takeoff_altitude,
                max_retries=cfg.takeoff_max_retries,
                timeout=cfg.takeoff_timeout,
                precision=cfg.takeoff_precision,
            )

            if not ok:
                yasmin.YASMIN_LOG_ERROR(
                    f"Takeoff failed after {cfg.takeoff_max_retries} attempts"
                )
                return ABORT

            drone.move_velocity(0.0, 0.0, 0.0, 0.0)
            drone.delay(1.0)

            saved = blackboard.get("nectar_takeoff_pose")
            if saved is None:
                captured = _capture_nectar_takeoff(drone)
                if captured is None:
                    yasmin.YASMIN_LOG_ERROR(
                        "Takeoff: could not capture nectar TAKEOFF origin"
                    )
                    return ABORT
                blackboard.set("nectar_takeoff_pose", captured)
                yasmin.YASMIN_LOG_INFO(
                    f"Saved home TAKEOFF origin "
                    f"({captured.position.x:.2f}, {captured.position.y:.2f}, "
                    f"{captured.position.z:.2f})"
                )
            else:
                drone.set_takeoff_position(saved)
                yasmin.YASMIN_LOG_INFO(
                    f"Restored home TAKEOFF origin "
                    f"({saved.position.x:.2f}, {saved.position.y:.2f}, "
                    f"{saved.position.z:.2f}) after re-takeoff"
                )

            if blackboard.get("grid") is None:
                position = drone.position
                if not isinstance(position, LocalPose):
                    return ABORT
                p = position.position
                takeoff_xyz: XYZ = (p.x, p.y, p.z)
                blackboard.set("takeoff_xyz", takeoff_xyz)
                blackboard.set("takeoff_yaw", float(position.yaw))
                grid = Grid(
                    search_width=cfg.search_area_width,
                    search_height=cfg.search_area_height,
                    grid_spacing=cfg.grid_spacing,
                    start_offset=cfg.grid_start_offset,
                )
                blackboard.set("grid", grid)

            yasmin.YASMIN_LOG_INFO(f"Takeoff complete at {cfg.search_alt}m")
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Takeoff: {e}")
            return ABORT


class ReturnToLaunch(State):
    """
    State machine node triggering the Return to Launch (RTL) sequence.
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])
        self._saver: FrameSaver | None = None
        self._anchor: XY | None = None

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        visited: list[VisitedBase] = blackboard.get("visited_bases")
        handler: ImageHandler = blackboard.get("image_handler")
        detector: Detector = blackboard.get("detector")

        self.pid_x: PIDController
        self.pid_y: PIDController
        self.pid_x, self.pid_y = blackboard.get("pid_controller")

        yasmin.YASMIN_LOG_INFO(f"RTL: bases={len(visited)}/{cfg.bases}")

        try:
            drone.rtl(altitude=cfg.search_alt, land=False)

            self.pid_x.reset()
            self.pid_y.reset()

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

            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"RTL failed: {e}")
            return ABORT

    def _pick(
            self,
            blackboard: Blackboard,
            drone: MavlinkDrone,
            cfg: Config,
            result: DetectionResult,
        ) -> tuple:  # Returns a tuple of x and y of the closest detection
            visited = blackboard.get("visited_bases")
            alt = drone.get_altitude(source=AltitudeSource.VISION)
            drone_x, drone_y = drone.position.position.x, drone.position.position.y
    
            best = None
            best_est = None
            best_dist = float("inf") #Infinite number
    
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
                    erro_x_pixel / ppm(alt, cfg.camera_fov_h, cfg.camera_width) + 2*cfg.image_offset_x
                    #offset because the camera is not centered in the drone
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
        
                    if (len(result) == 0 and alt>cfg.landing_altitude): #NOTE: When the drone loses detection (Melhorar aq)
                        yasmin.YASMIN_LOG_ERROR("LOST DETECTION IN PHASE 1...")
                        drone.move_velocity(
                            vx=output_x, vy=output_y, vz=output_z, vyaw=0.0
                            #Should continue to the direction of the base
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
                        erro_x_pixel / ppm(alt, cfg.camera_fov_h, cfg.camera_width) + 2*cfg.image_offset_x
                    )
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


class End(State):
    """
    Final state machine node for system cleanup and safe shutdown.
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        cfg: Config = blackboard.get("config")

        drone: VehicleDrone = blackboard.get("drone")
        if drone.is_armed:
            try:
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
                drone.land()
            except Exception as e:
                yasmin.YASMIN_LOG_ERROR(f"Cleanup land failed: {e}")

        handler: ImageHandler = blackboard.get("image_handler")
        try:
            handler.close()
        except Exception:
            pass

        visited: list[VisitedBase] = blackboard.get("visited_bases")
        yasmin.YASMIN_LOG_INFO(f"Done: bases={len(visited)}/{cfg.bases}")
        return SUCCEED
