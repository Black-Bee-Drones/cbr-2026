from __future__ import annotations

import time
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
from nectar.vision import C920Config, ImageHandler, ROSConfig
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from mapping.config import Config
from mapping.custom_types import XYZ, VisitedBase
from mapping.utils.grid import Grid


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

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        visited: list[VisitedBase] = blackboard.get("visited_bases")

        yasmin.YASMIN_LOG_INFO(f"RTL: bases={len(visited)}/{cfg.bases}")

        try:
            drone.rtl(altitude=cfg.search_alt, land=True)
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"RTL failed: {e}")
            return ABORT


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
