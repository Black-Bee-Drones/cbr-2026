"""Detecta, confirma e salva as posições 3D das bases livres."""

from time import monotonic
from traceback import format_exc

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED, TIMEOUT

from .mapping_utils import MapTracker


class MapBases(State):
    """Salva mapped_bases em metros (x, y, z), relativos ao takeoff."""

    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED, TIMEOUT])

    def execute(self, blackboard: Blackboard) -> str:
        """Confirma as bases livres em várias fotos antes de publicar o mapa."""
        try:
            camera = blackboard.get("camera")
            config = blackboard.get("config")
            takeoff_pose = blackboard.get("takeoff_pose")

            blackboard.set("active_detector", "base")

            if takeoff_pose is None:
                raise ValueError("Takeoff origin was not recorded.")

            # 1. Exige que os mesmos alvos apareçam em várias fotos.
            tracker = MapTracker(
                config,
                required_count=config.arena_base_count,
                min_confirmations=config.map_bases_min_dets_to_confirm,
            )

            deadline = monotonic() + config.map_bases_detection_timeout
            while monotonic() < deadline:
                objects = camera.take_photo(wait_for_new=True)["base_result"]
                if not isinstance(objects, list) or not objects:
                    continue

                # Posições (x, y, z), da maior para a menor confiança.
                candidates = [position for _, position in objects]
                tracker.update(candidates)
                if tracker.confirmed:
                    break

            # 2. Publica o mapa, independente se está confirmado ou não. Tratamento disso ocorre após o outcome
            mapped_bases = tracker.positions

            if not tracker.confirmed:
                YASMIN_LOG_WARN(
                    f"MapTracker timeout: {tracker.confirmations}/"
                    f"{tracker.min_confirmations} confirmations"
                )
                outcome = TIMEOUT
            else:
                blackboard.set("mapped_bases", mapped_bases)
                outcome = SUCCEED

            YASMIN_LOG_INFO(
                f"{len(mapped_bases)}/{tracker.required_count} free bases mapped in the "
                "takeoff frame."
                " Mapped bases:"
                f"{mapped_bases}"
            )
            return outcome

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
