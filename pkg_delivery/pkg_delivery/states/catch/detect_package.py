"""Detect the package closest to the mapped pickup position."""

from math import dist
from traceback import format_exc

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.states.recognition.mapping_utils import (
    detect_takeoff_objects,
)

# TODO: filtrar por pacote mais próximo do centro da imagem
# TODO: rotina de timeout no align, além de uma verificação de multiplos frames perdidos consecutivos
# TODO: adicionar return NOT_FOUND para sem detectção


class DetectPackage(State):
    """Select a package using only pkg_detector and its TAKEOFF position."""

    def __init__(self) -> None:
        """Register detection outcomes."""
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        """Keep a nearby package detection for the alignment state."""
        blackboard.set("package_detection", None)
        blackboard.set("package_detection_failed", False)
        try:
            camera = blackboard.get("camera")
            drone = blackboard.get("drone")
            config = blackboard.get("config")
            target_index = blackboard.get("target_package")
            target = blackboard.get("mapped_packages")[target_index]
            pkg_detector = blackboard.get("pkg_detector")
            takeoff_pose = blackboard.get("takeoff_pose")

            camera.image_processing_callback = lambda frame: detect_takeoff_objects(
                frame,
                pkg_detector,
                drone,
                takeoff_pose,
                config,
                class_name=config.package_class_name,
                confidence=config.pkg_yolo_conf,
                require_angle=True,
            )
            camera.open()
            objects = camera.take_photo()
            if not isinstance(objects, list):
                return SUCCEED
            candidates = []
            for package, position in objects:
                distance = dist(position, target)
                if distance <= config.pkg_rejection_radius_max:
                    candidates.append((package, distance))
            if candidates:
                selected, _ = min(
                    candidates,
                    key=lambda item: (
                        item[1],
                        -item[0].confidence,
                    ),
                )
                blackboard.set("package_detection", selected)
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            blackboard.set("package_detection_failed", True)
            YASMIN_LOG_ERROR(f"Package detection failed: {format_exc()}")
            return ABORT
