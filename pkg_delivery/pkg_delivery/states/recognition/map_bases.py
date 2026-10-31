"""Detecta, confirma e salva as posições 3D das bases livres."""

from time import monotonic
from traceback import format_exc

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED, TIMEOUT

from .mapping_utils import MapTracker, detect_takeoff_objects


class MapBases(State):
    """Salva mapped_bases em metros (x, y, z), relativos ao takeoff."""

    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED, TIMEOUT])

    def execute(self, blackboard: Blackboard) -> str:
        """Confirma as bases livres em várias fotos antes de publicar o mapa."""
        try:
            camera = blackboard.get("camera")
            drone = blackboard.get("drone")
            config = blackboard.get("config")
            base_detector = blackboard.get("base_detector")
            takeoff_pose = blackboard.get("takeoff_pose")

            if takeoff_pose is None:
                raise ValueError("Takeoff origin was not recorded.")

            # 1. O tamanho de cada base na imagem fornece sua distância.
            # Assim, uma mesma foto pode conter bases com alturas diferentes.
            def detect_bases(frame):
                try:
                    return detect_takeoff_objects(
                        frame,
                        base_detector,
                        drone,
                        takeoff_pose,
                        config,
                        class_name=config.base_class_name,
                        confidence=config.base_yolo_conf,
                        physical_size_m=(
                            config.delivery_base_width_m,
                            config.delivery_base_length_m,
                        ),
                    )

                except Exception:
                    YASMIN_LOG_WARN(format_exc())
                    return []

            old_callback = camera.image_processing_callback
            camera.image_processing_callback = detect_bases

            # 2. Exige que os mesmos alvos apareçam em várias fotos.
            tracker = MapTracker(
                config,
                required_count=config.arena_base_count,
                min_confirmations=config.map_bases_min_dets_to_confirm,
            )
            deadline = monotonic() + config.map_bases_detection_timeout
            while monotonic() < deadline:
                objects = camera.take_photo(wait_for_new=True)
                if not isinstance(objects, list) or not objects:
                    continue

                # Posições (x, y, z), da maior para a menor confiança.
                candidates = [position for _, position in objects]
                tracker.update(candidates)
                if tracker.confirmed:
                    break

            # 3. Publica o mapa, independente se está confirmado ou não. Tratamento disso ocorre após o outcome
            mapped_bases = tracker.positions
            blackboard.set("mapped_bases", mapped_bases)

            if not tracker.confirmed:
                YASMIN_LOG_WARN(
                    f"MapTracker timeout reached, {len(mapped_bases)}/{tracker.required_count} bases found"
                )
                outcome = TIMEOUT
            else:
                outcome = SUCCEED

            YASMIN_LOG_INFO(
                f"{len(mapped_bases)}/{tracker.required_count} free bases mapped in the "
                "takeoff frame."
                "Mapped bases:"
                f"{mapped_bases}"
            )
            camera.image_processing_callback = old_callback
            return outcome

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
