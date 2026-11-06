"""Map packages from one photo and select the leftmost detection."""

from traceback import format_exc

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED


class MapPackages(State):
    """Save package positions (x, y, z) and select the leftmost package."""

    def __init__(self) -> None:
        super().__init__(outcomes=[CANCEL, SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            camera = blackboard.get("camera")
            blackboard.set("active_detector", "package")
            objects = camera.take_photo()["pkg_result"]
            if not isinstance(objects, list) or not objects:
                YASMIN_LOG_ERROR("No packages detected in the photo.")
                return ABORT

            # Retain all positions in detector order; each item is (detection, XYZ).
            mapped_packages = [position for _, position in objects]
            blackboard.set("mapped_packages", mapped_packages)

            # The detection center's smallest pixel X is the leftmost in the photo.
            target_index = min(
                range(len(objects)),
                key=lambda index: objects[index][0].center[0],
            )
            blackboard.set("target_package", target_index)

            YASMIN_LOG_INFO(f"Mapped packages: {mapped_packages}")
            YASMIN_LOG_INFO(f"Selected leftmost package at index {target_index}.")
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
