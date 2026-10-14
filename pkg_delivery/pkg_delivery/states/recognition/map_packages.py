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

                if start_time - time() >= config.map_packages_detection_timeout:
                    timeout = True

            if timeout:
                return TIMEOUT

            # TODO: calculo da posição takeoff, considerar que
            # o drone vai estar em cima da phase-4

            mapped_packages = [[0.0, 0.0] for _ in range(3)] # Alterar quando resolver o TODO
            blackboard.set("mapped_packages", mapped_packages)

            return SUCCEED

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL

