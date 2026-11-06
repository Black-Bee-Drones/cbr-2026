from traceback import format_exc

from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config


class GoToPackage(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: VehicleDrone = blackboard.get("drone")
            config: Config = blackboard.get("config")

            current_package = blackboard.get("target_package")
            # Fica melhor se a gente usar bases e não pacotes para a movimentação inicial,
            # a detecção de pacotes a gente faz no movimento de align
            pkg_x, pkg_y, _ = blackboard.get("mapped_packages")[current_package]

            YASMIN_LOG_INFO(
                f"Navigating to ({pkg_x}x, {pkg_y}y), package index: {current_package}"
            )
            if not drone.move_to(
                z=config.takeoff_height, reference=MoveReference.TAKEOFF
            ):
                YASMIN_LOG_ERROR("Failed to navigate in z axis")
                return ABORT

            success = drone.move_to(
                x=pkg_x,
                y=pkg_y,
                z=config.takeoff_height,
                reference=MoveReference.TAKEOFF,
            )

            if success:
                YASMIN_LOG_INFO("Successful navigation")
                return SUCCEED

            YASMIN_LOG_INFO("Navigation failed")
            return ABORT

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
