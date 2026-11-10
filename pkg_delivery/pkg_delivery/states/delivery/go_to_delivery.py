"""Navigate to a mapped free base using the takeoff reference frame."""

from traceback import format_exc

from nectar.control import MoveReference
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED


class GoToDelivery(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone = blackboard.get("drone")
            config = blackboard.get("config")
            bases = blackboard.get("mapped_bases")
            used = blackboard.get("used_bases")
            available = [index for index in range(len(bases)) if index not in used]

            if not available:
                YASMIN_LOG_ERROR("No mapped free base is available for delivery.")
                return ABORT

            # Usa a próxima coordenada predefinida ainda disponível.
            index = min(available)

            x, y, _ = bases[index]

            drone.move_velocity()

            if not drone.move_to(
                z=config.takeoff_height, reference=MoveReference.TAKEOFF
            ):
                return ABORT

            if not drone.move_to(
                x=x, y=y, z=config.takeoff_height, reference=MoveReference.TAKEOFF
            ):
                return ABORT

            blackboard.set("target_base", index)

            YASMIN_LOG_INFO(f"Navigating to free base {index}: ({x:.2f}, {y:.2f}).")
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
