from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_INFO, Blackboard, State
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL

from pkg_delivery.config import Config

class GoToRoof(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        config: Config = blackboard.get("config")

        drone.move_velocity()

        YASMIN_LOG_INFO(f"Traveling to phase-4 roof at ({config.roof_x}x, {config.roof_y}y)")
        success = drone.move_to(x=config.roof_x, y=config.roof_y, z=config.takeoff_height, reference=MoveReference.TAKEOFF)

        if success:
            YASMIN_LOG_INFO("Successful phase-4 roof navigation")
            return SUCCEED

        YASMIN_LOG_INFO("Failed to navigate to phase-4 roof")
        return CANCEL

