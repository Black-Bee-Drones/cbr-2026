from typing import Optional, Union
from traceback import print_exc

from nectar.vision.camera.handler import ImageHandler
from nectar.vision.camera.factory import (
    ROSConfig,
    ROSDepthConfig,
    IMX219Config,
)

from pkg_delivery import Config

from yasmin import YASMIN_LOG_ERROR, State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT, CANCEL

from nectar.control.vehicle.drone import VehicleDrone
from nectar.control import (
    MavlinkConfig,
    MavrosConfig,
    AltitudeSource,
    MavrosDrone,
    MavlinkDrone,
    PoseSource,
    DroneFactory
)

class Initialize(State):
    def __init__(self, config: Config):
        super().__init__(outcomes=[SUCCEED, ABORT, CANCEL])
        self.config: Config = config

    def execute(self, blackboard: Blackboard) -> str:
        try:
            blackboard.set("drone", self._make_drone())
            blackboard.set("camera", self._make_camera())
            return SUCCEED

        except Exception as e:
            print_exc()
            return CANCEL

    def _make_drone(self) -> VehicleDrone:
        match self.config.drone_type:
            case "mavlink":
                drone_config = MavlinkConfig(
                    pose_source=PoseSource.VISION,
                    connection_string=self.config.connection_string,
                    expect_lidar=self.config.expect_lidar,
                    start_driver=False,
                    vision_pose_topic=self.config.vision_pose_topic
                )
            case "mavros":
                drone_config = MavrosConfig(
                    pose_source=PoseSource.VISION,
                    connection_string=self.config.connection_string,
                    expect_lidar=self.config.expect_lidar,
                    start_driver=False,
                )
            case _:
                raise ValueError(f"Drone type {self.config.drone_type} not availabe")

        drone = DroneFactory.create(self.config.drone_type, drone_config)

        if not isinstance(drone, VehicleDrone):
            raise TypeError(f"Expected VehicleDrone for drone_type={self.config.drone_type!r}")
        return drone 

    def _make_camera(self) -> ImageHandler:
        if self.config.image_source.startswith("/"):
            return ImageHandler(
                self.config.image_source,
                config=ROSConfig(topic=self.config.image_source),
            )
        if self.config.image_source == "imx219":
            return ImageHandler(
                "imx219",
                config=IMX219Config(
                    sensor_id=0,
                    width=self.config.camera_width,
                    height=self.config.camera_height,
                    flip=self.config.camera_flip,
                ),
            )
        return ImageHandler(self.config.image_source)

