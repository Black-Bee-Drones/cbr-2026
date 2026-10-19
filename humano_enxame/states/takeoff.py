import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from ..tello import DroneTello

from ..constants import (
    TAKEOFF_HEIGHT,
)

class Takeoff(State):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        if "tello" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("tello not available...")
            return ABORT

        tello: DroneTello  = blackboard["tello"]

        try:
            yasmin.YASMIN_LOG_INFO("Starting TAKEOFF...")

            try:
                tello.takeoff(TAKEOFF_HEIGHT)
            except Exception as e:
                yasmin.YASMIN_LOG_INFO(f"TAKEOFF FAILED... ABORTING")
                return ABORT
            
            yasmin.YASMIN_LOG_INFO("TAKEOFF completed.")

            return SUCCEED

        except KeyboardInterrupt:
            yasmin.YASMIN_LOG_INFO("ABORTING")
            return ABORT
        
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"TAKEOFF Failed: {e}")
            return ABORT
