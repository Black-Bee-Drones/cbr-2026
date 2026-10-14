from traceback import format_exc

from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL

from pkg_delivery.config import Config

class GoToDelivery(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        config: Config = blackboard.get("config")

        drone.move_velocity()

        try:
            current_base = blackboard.get("target_package")
            success = drone.move_to(
                x=config.delivery_coords[current_base][0],
                y=config.delivery_coords[current_base][1],
                reference=MoveReference.TAKEOFF
            )

            if success:
                next_base = min(3, (current_base + 1))
                blackboard.set("target_package", next_base)
                return SUCCEED

            YASMIN_LOG_INFO("Delivery navigation failed")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL

