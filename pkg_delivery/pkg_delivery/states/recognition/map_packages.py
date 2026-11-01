"""Detecta, confirma e salva as posições 3D dos pacotes."""

from math import hypot
from time import monotonic
from traceback import format_exc

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED, TIMEOUT

from .mapping_utils import MapTracker, detect_takeoff_objects


class MapPackages(State):
    """Salva mapped_packages em metros (x, y, z), relativos ao takeoff."""

    def __init__(self) -> None:
        super().__init__(outcomes=[CANCEL, SUCCEED, ABORT, TIMEOUT])

    def execute(self, blackboard: Blackboard) -> str:
        """Confirma o mapa e seleciona o pacote mais próximo do takeoff."""
        camera = blackboard.get("camera")
        blackboard.set("active_detector", "package")
        try:
            drone = blackboard.get("drone")
            config = blackboard.get("config")
            ai_detector = blackboard.get("ai_detector")
            takeoff_pose = blackboard.get("takeoff_pose")
            if takeoff_pose is None:
                raise ValueError("Takeoff origin was not recorded.")

            # 1. Cada foto retorna detecções e suas posições no takeoff.
            def detect_packages(frame):
                return detect_takeoff_objects(
                    frame,
                    ai_detector,
                    drone,
                    takeoff_pose,
                    config,
                    class_name=config.package_class_name,
                    confidence=config.yolo_conf,
                    require_angle=True,
                )

            camera.image_processing_callback = detect_packages
            camera.open()

            # 2. Exige que os mesmos alvos apareçam em várias fotos.
            tracker = MapTracker(
                config,
                required_count=config.arena_base_count,
                min_confirmations=config.map_packages_min_dets_to_confirm,
            )
            deadline = monotonic() + config.map_packages_detection_timeout
            YASMIN_LOG_INFO("Starting packages mapping")

            while monotonic() < deadline:
                objects = camera.take_photo()
                if not isinstance(objects, list) or not objects:
                    continue

                # Posições (x, y, z), da maior para a menor confiança.
                candidates = [position for _, position in objects]
                tracker.update(candidates)
                if tracker.confirmed:
                    break

            # 3. Publica o mapa, independente se está confirmado ou não. Tratamento disso ocorre após o outcome
            mapped_packages = tracker.positions
            blackboard.set("mapped_packages", mapped_packages)

            if not tracker.confirmed:
                YASMIN_LOG_WARN(
                    f"MapTracker timeout reached, {len(mapped_packages)}/{tracker.required_count} bases found"
                )
                outcome = TIMEOUT
            else:
                outcome = SUCCEED

            YASMIN_LOG_INFO(f"Mapped packages: {mapped_packages}")

            # A distância ao takeoff considera os três eixos: X, Y e Z.
            target_index = min(
                range(len(mapped_packages)),
                key=lambda index: hypot(*mapped_packages[index]),
            )

            blackboard.set("target_package", target_index)
            YASMIN_LOG_INFO(
                f"{len(mapped_packages)} packages mapped in the takeoff frame."
            )
            return outcome

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
