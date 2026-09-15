from __future__ import annotations
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import yasmin
from ament_index_python.packages import get_package_share_directory
from nectar.ai import Detector
from nectar.control import (
    AltitudeSource,
    DroneFactory,
    MavlinkConfig,
    MavrosConfig,
    MoveReference,
    NavigationMethod,
    PoseSource,
)
from nectar.control.vehicle.drone import VehicleDrone
from nectar.control.vehicle.types import LocalTarget, Vec3
from nectar.vision import ImageHandler, IMX219Config, ROSConfig
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from yasmin_ros.yasmin_node import YasminNode

from mapping.config import Config
from mapping.custom_types import VisitedBase, XYZ
from mapping.utils.grid import Grid
from mapping.utils.frame_sink import (
    MISSION_FRAME_TOPIC,
    init_mission_recorder,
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
    if cfg.model_source:
        return cfg.model_source
    share = Path(get_package_share_directory("mapping")) / "models" / "best.pt"
    if share.is_file():
        return str(share)
    return "blackbeedrones/cbr-25-base:best.pt"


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


def _make_camera(cfg) -> ImageHandler:
    if cfg.image_source.startswith("/"):
        return ImageHandler(
            cfg.image_source,
            config=ROSConfig(topic=cfg.image_source),
        )
    if cfg.image_source == "imx219":
        return ImageHandler(
            "imx219",
            config=IMX219Config(
                sensor_id=0,
                width=cfg.camera_width,
                height=cfg.camera_height,
                flip=cfg.camera_flip,
            ),
        )
    return ImageHandler(cfg.image_source)


class Initialize(State):
    def __init__(self, config: Config) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])
        self.config: Config = config

    def execute(self, blackboard: Blackboard) -> str:
        cfg: Config = self.config
        try:
            blackboard["config"] = cfg

            blackboard["drone"] = _make_drone(cfg)

            detector = Detector(
                _resolve_model(cfg),
                confidence_threshold=cfg.yolo_conf,
            )
            detector.load()
            detector.detect(
                np.zeros((cfg.yolo_imgsz, cfg.yolo_imgsz, 3), dtype=np.uint8)
            )
            blackboard["detector"] = detector

            blackboard["image_handler"] = _make_camera(cfg)

            blackboard["current_target_waypoint"] = None
            blackboard["current_detection"] = None

            blackboard["grid"] = None
            blackboard["takeoff_xyz"] = None
            blackboard["takeoff_yaw"] = None
            # Home TAKEOFF origin; restored after re-takeoff (takeoff() re-stamps).
            blackboard["takeoff_position"] = None
            blackboard["visited_bases"] = []
            blackboard["max_bases_to_visit"] = cfg.bases
            blackboard["ignored_bases"] = []

            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Initialize: {e}")
            return ABORT


        
class Takeoff(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        if "drone" not in blackboard or blackboard["drone"] is None:
            yasmin.YASMIN_LOG_ERROR("Takeoff: drone missing on blackboard")
            return ABORT

        drone: VehicleDrone = blackboard["drone"]
        cfg: Config = blackboard["config"]
        try:
            ok = drone.takeoff(altitude=cfg.takeoff_altitude,
                          max_retries=cfg.takeoff_max_retries, 
                          timeout=cfg.takeoff_timeout,
                          precision=cfg.takeoff_precision
                          )

            if not ok:
                yasmin.YASMIN_LOG_ERROR("Takeoff failed")
                return ABORT
            drone.move_to(
                x=0.0,
                y=0.0,
                z=cfg.search_alt,
                reference=MoveReference.TAKEOFF,
                altitude_source=AltitudeSource.VISION,
                method=NavigationMethod.PID,
                precision=cfg.altitude_tolerance,
                timeout=15.0,
            )
            drone.move_velocity(0.0, 0.0, 0.0, 0.0)
            drone.delay(1.0)

            saved = blackboard["takeoff_position"]
            if saved is None:
                captured = _capture_nectar_takeoff(drone)
                if captured is None:
                    yasmin.YASMIN_LOG_ERROR(
                        "Takeoff: could not capture nectar TAKEOFF origin"
                    )
                    return ABORT
                blackboard["takeoff_position"] = captured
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

            if blackboard["grid"] is None:
                p = drone.position.position
                takeoff_xyz: XYZ = (p.x, p.y, p.z)
                blackboard["takeoff_xyz"] = takeoff_xyz
                blackboard["takeoff_yaw"] = float(drone.position.yaw)

                grid = Grid(
                    search_width=cfg.search_area_width,
                    search_height=cfg.search_area_height,
                    grid_spacing=cfg.grid_spacing,
                    initial_position=(0.0, 0.0),
                    start_offset=cfg.grid_start_offset,
                )

                blackboard["grid"] = grid

            yasmin.YASMIN_LOG_INFO(f"Takeoff complete at {cfg.search_alt}m")
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Takeoff: {e}")
            return ABORT



class ReturnToLaunch(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])
        self.drone: VehicleDrone

    def execute(self, blackboard: Blackboard) -> str:
        if "drone" not in blackboard or blackboard["drone"] is None:
            yasmin.YASMIN_LOG_ERROR("RTL: drone missing on blackboard")
            return ABORT

        self.drone: VehicleDrone = blackboard["drone"]
        cfg: Config = blackboard["config"]
        visited: List[VisitedBase] = blackboard["visited_bases"]
        max_bases: int = blackboard["max_bases_to_visit"]
        grid: Optional[Grid] = blackboard["grid"]

        progress = ""
        if grid is not None:
            progress = (
                f", waypoints={grid.num_visited()}/{grid.num_waypoints()}"
            )
        yasmin.YASMIN_LOG_INFO(
            f"RTL: bases={len(visited)}/{max_bases}{progress}"
        )

        try:
            self.drone = blackboard["drone"]
            yasmin.YASMIN_LOG_INFO(f"Returning to launch at {self.drone.get_altitude()}m...")
            self.drone.rtl(
                altitude=cfg.search_alt,
                land=True,
            )
            self.drone.delay(2.0)
            return SUCCEED


        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"ReturnToLaunch: {e}")
            return ABORT

class End(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.drone : VehicleDrone 

    def execute(self, blackboard: Blackboard) -> str:

        if "drone" not in blackboard or blackboard["drone"] is None:
            yasmin.YASMIN_LOG_ERROR("End: drone missing on blackboard")
            return ABORT

        self.drone = blackboard["drone"]

        try:
            yasmin.YASMIN_LOG_INFO("Landing...")
            self.drone.land()
            self.drone.delay(3.0)
            yasmin.YASMIN_LOG_INFO("Landed successfully.")

            return SUCCEED

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"End: {e}")
            return ABORT