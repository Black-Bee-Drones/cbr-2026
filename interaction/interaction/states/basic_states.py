from __future__ import annotations

from typing import Optional

import yasmin
from nectar.control import (
    AltitudeSource,
    DroneFactory,
    MavlinkConfig,
    MavrosConfig,
    PoseSource,
    VehicleDrone,
    MoveReference
)
from nectar.control.vehicle.types import LocalTarget, Vec3
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED
from yasmin_ros.yasmin_node import YasminNode

from interaction.config import Config
from interaction.states.common import (
    announce,
    announce_info,
    bb_get,
    hold,
    takeoff_keeping_home,
)
from interaction.utils.camera import make_camera
from interaction.utils.flight_log import FlightLog
from interaction.utils.frame_saver import FrameSaver
from interaction.utils.image_publisher import ImagePublisher
from interaction.utils.recognizer import GestureRecognizer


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


class Initialize(State):
    """Creates drone, camera, gesture models and the judge visualization."""

    def __init__(self, config: Config) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])
        self.config = config

    def execute(self, blackboard: Blackboard) -> str:
        cfg = self.config
        try:
            if cfg.camera_facing not in ("front", "back", "left", "right"):
                raise ValueError(
                    f"camera_facing must be 'front', 'back', 'left' or 'right': {cfg.camera_facing}"
                )

            blackboard.set("config", cfg)
            blackboard.set("home", None)  # LocalTarget of the first takeoff
            blackboard.set("airborne", False)
            blackboard.set("landings", [])  # takeoff-frame XY of each landing
            blackboard.set("drone", _make_drone(cfg))

            handler = make_camera(cfg)
            handler.open()
            blackboard.set("image_handler", handler)

            recognizer = GestureRecognizer(cfg, log=yasmin.YASMIN_LOG_INFO)
            recognizer.start()  # builds the TensorRT engines on the first run
            blackboard.set("recognizer", recognizer)

            saver = None
            if cfg.save_debug_frames:
                saver = FrameSaver(
                    cfg.saved_frames_dir,
                    every_n=cfg.debug_every_n,
                    jpeg_quality=cfg.debug_jpeg_quality,
                )
                saver.start()
            blackboard.set("frame_saver", saver)
            blackboard.set("flight_log", None)  # created at the first takeoff

            publisher = None
            if cfg.publish_image:
                publisher = ImagePublisher(
                    YasminNode.get_instance(),
                    cfg.image_topic,
                    every_n=cfg.publish_every_n,
                    jpeg_quality=cfg.debug_jpeg_quality,
                )
                yasmin.YASMIN_LOG_INFO(f"Annotated frames on {cfg.image_topic}")
            blackboard.set("image_publisher", publisher)

            yasmin.YASMIN_LOG_INFO(
                f"Initialized: camera={cfg.image_source} ({cfg.camera_facing}), "
                f"approach right={cfg.approach_left:.2f} back={cfg.approach_forward:.2f} "
                f"h={cfg.approach_height:.2f}, bases={cfg.bases}"
            )
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Initialize failed: {e}")
            return ABORT


class Takeoff(State):
    """Takes off; the first takeoff is stored as home for the whole mission."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        home: Optional[LocalTarget] = blackboard.get("home")

        try:
            if home is None:
                current = drone.position_as_target
                if not isinstance(current, LocalTarget):
                    yasmin.YASMIN_LOG_ERROR("Takeoff: no vision pose to use as home")
                    return ABORT
                home = LocalTarget(
                    position=Vec3(current.position.x, current.position.y, current.position.z),
                    yaw=current.yaw,
                )
                if cfg.confirm_first_takeoff:
                    input("ENTER para decolar ")
                if cfg.save_images and blackboard.get("flight_log") is None:
                    blackboard.set(
                        "flight_log",
                        FlightLog(cfg.logs_dir, jpeg_quality=cfg.debug_jpeg_quality),
                    )

            announce_info("Decolagem autonoma...")
            if not takeoff_keeping_home(drone, cfg, home):
                yasmin.YASMIN_LOG_ERROR("Takeoff failed (arm refused or no liftoff)")
                return ABORT

            blackboard.set("airborne", True)
            if blackboard.get("home") is None:
                blackboard.set("home", home)
            yasmin.YASMIN_LOG_INFO(
                f"Takeoff complete, reference = first takeoff "
                f"({home.position.x:.2f}, {home.position.y:.2f}, yaw={home.yaw:.2f})"
            )
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Takeoff: {e}")
            return ABORT


class ReturnToLaunch(State):
    """Autonomous return to the takeoff pad (doubles the score after >= 1 base)."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        landings: list = blackboard.get("landings")

        if not blackboard.get("airborne"):
            yasmin.YASMIN_LOG_WARN("RTL: drone is on the ground, not flying home")
            return SUCCEED

        announce(f"RETORNANDO PARA A BASE DE DECOLAGEM ({len(landings)}/{cfg.bases} bases)")
        try:
            hold(drone)
            # Climb by the vision height (same reference as approach_height). rtl(altitude=...)
            # would measure it with the lidar, from whatever is underneath: over the
            # maze roof the drone would climb far above rtl_altitude.
            drone.move_to(
                z=cfg.rtl_altitude,
                reference=MoveReference.TAKEOFF,
                altitude_source=AltitudeSource.VISION,
            )
            drone.rtl(altitude=None, land=False)
            drone.move_to(x=0, y=0, z=0, yaw=0, reference=MoveReference.TAKEOFF)
            drone.land()
            blackboard.set("airborne", False)
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"RTL failed: {e}")
            return ABORT


class End(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        # Initialize may have failed halfway, so every key is optional here.
        drone: Optional[VehicleDrone] = bb_get(blackboard, "drone")
        if drone is not None and drone.is_armed:
            try:
                hold(drone)
                drone.land()
            except Exception as e:
                yasmin.YASMIN_LOG_ERROR(f"Cleanup land failed: {e}")

        for key, method in (
            ("image_handler", "close"),
            ("recognizer", "close"),
            ("frame_saver", "stop"),
            ("flight_log", "close"),  # waits for every queued photo
            ("image_publisher", "close"),
        ):
            obj = bb_get(blackboard, key)
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass

        landings = bb_get(blackboard, "landings") or []
        for i, (x, y) in enumerate(landings, start=1):
            yasmin.YASMIN_LOG_INFO(f"Pouso {i}: x={x:.2f} y={y:.2f}")
        yasmin.YASMIN_LOG_INFO(f"Done: {len(landings)} landings")
        return SUCCEED
