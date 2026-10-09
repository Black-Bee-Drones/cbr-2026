import types
from typing import Optional, Union
from traceback import print_exc
import pathlib

from nectar.vision.camera.handler import ImageHandler
from nectar.vision.camera.factory import (
    ROSConfig,
    ROSDepthConfig,
    IMX219Config,
)

from pkg_delivery import Config
from pkg_delivery.battery_telemetry import VoltageMonitor

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL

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

from nectar.ai import DetectionResult, Detector

class Initialize(State):
    def __init__(self, config: Config):
        super().__init__(outcomes=[SUCCEED, CANCEL])
        self.config: Config = config

    def execute(self, blackboard: Blackboard) -> str:
        try:
            blackboard.set("drone", self._make_drone())
            blackboard.set("camera", self._make_camera())
            blackboard.set("battery", VoltageMonitor())
            blackboard.set("base_detector", self._load_detector("base_detector", self.config.land_model_source, self.config.land_yolo_conf))
            blackboard.set("pkg_detector", self._load_detector("pkg_detector", self.config.pkg_model_source, self.config.pkg_yolo_conf))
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

    @staticmethod
    def _load_detector(label: str, source: str, conf: float) -> Detector:
        YASMIN_LOG_INFO(f'Load Detector({label})...')
        if source and pathlib.Path(source).is_absolute() and not pathlib.Path(source).is_file():
            raise FileNotFoundError(
                f'{label} model does not exist at {source}. '
                'Rebuild and source the indoor package to update installed models.'
            )
        detector = Detector(model_source=source, confidence_threshold=conf)
        detector.load()
        YASMIN_LOG_INFO(f'successful start Detector({label})!')
        return detector
