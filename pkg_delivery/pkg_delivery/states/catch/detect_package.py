import math
import time
import cv2
import numpy as np
from traceback import format_exc

from nectar.ai import DetectionResult, Detector
from nectar.vision.camera.handler import ImageHandler
from yasmin import Blackboard, State, YASMIN_LOG_ERROR
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from pkg_delivery.config import Config

# TODO: filtrar por pacote mais próximo do centro da imagem
# TODO: rotina de timeout no align, além de uma verificação de multiplos frames perdidos consecutivos
# TODO: adicionar return NOT_FOUND para sem detectção
# TODO: remover 

class DetectPackage(State):
    """Detect one package and pass the measurement to Align."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])
        self._camera = None

    def execute(self, blackboard: Blackboard) -> str:
        # Clear the previous measurement so a lost frame cannot reuse it.
        blackboard.set("package_detection", None)
        blackboard.set("package_detection_failed", False)

        try:
            camera: ImageHandler = blackboard.get("camera")
            detector: Detector = blackboard.get("pkg_detector")
            config: Config = blackboard.get("config")

            camera.image_processing_callback = lambda frame: detector.detect(frame, config.pkg_yolo_conf)
            if camera is not self._camera:
                camera.open()
                for _ in range(config.pkg_detect_warmup_frames):
                    camera.take_photo()
                self._camera = camera

            result: DetectionResult = camera.take_photo()
            if result is None:
                return SUCCEED

            bases = result.filter_by_class(["delivery_base"]).detections
            packages = result.filter_by_class(["package"]).detections
            for package in packages:
                for base in bases:
                    if (base.xyxy[0] <= package.center[0] <= base.xyxy[2]
                            and base.xyxy[1] <= package.center[1] <= base.xyxy[3]):
                        blackboard.set("package_detection", package)
                        return SUCCEED

            # Align stops the drone when there is no valid package.
            return SUCCEED

        except Exception:
            blackboard.set("package_detection_failed", True)
            YASMIN_LOG_ERROR(f"Erro na detecção do pacote: {format_exc()}")
            return ABORT
