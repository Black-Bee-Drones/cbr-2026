from traceback import format_exc

from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL

from pkg_delivery.config import Config

# TODO: dar uma descidinha pra detecção do pacote ficar melhor

class GoToPackage(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: VehicleDrone = blackboard.get("drone")
            config: Config = blackboard.get("config")

            drone.move_velocity()

            current_package = blackboard.get("target_package")
            pkg_x, pkg_y, _ = blackboard.get("mapped_packages")[current_package]

            YASMIN_LOG_INFO(f"Navigating to ({pkg_x}x, {pkg_y}y), package index: {current_package}")
            if not drone.move_to(z=config.takeoff_height, reference=MoveReference.TAKEOFF):
                return CANCEL
            success = drone.move_to(
                x=pkg_x,
                y=pkg_y,
                z=config.takeoff_height,
                reference=MoveReference.TAKEOFF
            )

            if success:
                YASMIN_LOG_INFO("Successful navigation")
                return SUCCEED

            YASMIN_LOG_INFO("Navigation failed")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL

