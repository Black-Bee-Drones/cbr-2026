import yasmin

from ..tello import DroneTello
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT


class Land(State):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        if "tello" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Tello not available...")
            return ABORT

        tello:DroneTello = blackboard["tello"]

        try:
            yasmin.YASMIN_LOG_INFO("LANDING...")

            tello.land()
            
            yasmin.YASMIN_LOG_INFO("LANDING completed.")

            return SUCCEED

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"LANDING Failed: {e}")
            return ABORT