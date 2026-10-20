from math import radians, tan
from time import time
from traceback import format_exc
from typing import Any, Union, Final

from pkg_delivery.config import Config

from nectar.ai import DetectionResult, Detector
from nectar.control import VehicleDrone
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, State, Blackboard
from yasmin_ros.basic_outcomes import CANCEL, TIMEOUT

GO_TO: Final = "go_to"
ALIGN: Final = "align"

class DetectDeliveryBase(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[GO_TO, ALIGN, CANCEL, TIMEOUT])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            camera: ImageHandler = blackboard.get("camera")
            config: Config = blackboard.get("config")
            base_detector: Detector = blackboard.get("base_detector")

            meters_per_pixel_x = (
                2 * config.takeoff_height * tan(radians(config.camera_fov_h / 2))
                / config.camera_width
            )
            meters_per_pixel_y = (
                2 * config.takeoff_height * tan(radians(config.camera_fov_v / 2))
                / config.camera_height
            )
            drone_center_y = config.camera_height_center + config.camera_height_offset

            start_time = time()
            timeout = False
            detected = 0
            detections_result = []

            camera.image_processing_callback = lambda frame: base_detector.detect(frame, config.base_yolo_conf)

            while not timeout:
                detection: Union[DetectionResult, Any] = camera.take_photo()
                if isinstance(detection, DetectionResult) and detection.detections:
                    closest_base = min(
                        detection.detections,
                        key=lambda base: (
                            ((base.center[0] - config.camera_width_center) * meters_per_pixel_x) ** 2
                            + ((base.center[1] - drone_center_y) * meters_per_pixel_y) ** 2
                        ),
                    )
                    detected += 1
                    detections_result.append(closest_base)

                if detected >= config.map_packages_min_dets_to_confirm:
                    break

                if time() - start_time >= config.map_packages_detection_timeout:
                    timeout = True

            if timeout:
                return TIMEOUT

            center_x = sum(base.center[0] for base in detections_result) / detected
            center_y = sum(base.center[1] for base in detections_result) / detected
            blackboard.set("delivery_base_center", (center_x, center_y))

            if(abs(center_x - config.camera_width_center) <= config.delivery_base_align_threshold_x
               and abs(center_y - drone_center_y) <= config.delivery_base_align_threshold_y):
                return GO_TO
            else:
                return ALIGN

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL

