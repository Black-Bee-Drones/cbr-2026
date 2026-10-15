from math import radians, tan
from time import time
from traceback import format_exc
from typing import Any, Union

from nectar.ai import DetectionResult, Detector
from nectar.control import VehicleDrone
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL, TIMEOUT

from pkg_delivery.config import Config

class MapPackages(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL, TIMEOUT])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: VehicleDrone = blackboard.get("drone")
            camera: ImageHandler = blackboard.get("camera")
            config: Config = blackboard.get("config")
            base_detector: Detector = blackboard.get("base_detector")

            start_time = time()
            timeout = False
            detected = 0
            detections_result = []

            camera.image_processing_callback = lambda frame: base_detector.detect(frame, config.base_yolo_conf)

            while not timeout:
                detection: Union[DetectionResult, Any] = camera.take_photo()
                if len(detection) == 3:
                    detected += 1
                    detections_result.append(sorted(detection.detections, key=lambda detection: detection.center[0]))

                if detected >= config.map_packages_min_dets_to_confirm:
                    break

                if time() - start_time >= config.map_packages_detection_timeout:
                    timeout = True

            if timeout:
                return TIMEOUT

            meters_per_pixel_x = (
                2 * config.takeoff_height * tan(radians(config.camera_fov_h / 2))
                / config.camera_width
            )
            
            meters_per_pixel_y = (
                2 * config.takeoff_height * tan(radians(config.camera_fov_v / 2))
                / config.camera_height
            )
            
            drone_center_y = config.image_center_y + config.image_offset_y
            
            mapped_packages = []
            for package_detections in zip(*detections_result):
                center_x = sum(det.center[0] for det in package_detections) / detected
                center_y = sum(det.center[1] for det in package_detections) / detected
                mapped_packages.append([
                    config.roof_x + (drone_center_y - center_y) * meters_per_pixel_y,
                    config.roof_y - (center_x - config.image_center_x) * meters_per_pixel_x,
                ])
            
            blackboard.set("mapped_packages", mapped_packages)

            return SUCCEED

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL

