from nectar.control import VehicleDrone
from yasmin import Blackboard, State, YASMIN_LOG_ERROR, YASMIN_LOG_INFO
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL

from nectar.control import MoveReference

from traceback import format_exc

class NormalRTL(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: VehicleDrone = blackboard.get("drone")
            config = blackboard.get("config")

            rtl_altitude = config.rtl_altitude

            YASMIN_LOG_INFO(f"Ascending to {rtl_altitude}")
            drone.move_to(z=rtl_altitude)

            YASMIN_LOG_INFO("Returning to Launch (normal rtl)")
            success = drone.rtl(land=True)

            if success:
                YASMIN_LOG_INFO("Successful NormalRTL")
                return SUCCEED

            YASMIN_LOG_INFO("NormalRTL failed")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL

        finally:
            self.stop_debug(blackboard)

    @staticmethod
    def stop_debug(blackboard: Blackboard) -> None:
        try:
            if blackboard.contains("stop_debug_handler"):
                blackboard.get("stop_debug_handler")()
        except Exception:
            YASMIN_LOG_ERROR(format_exc())

