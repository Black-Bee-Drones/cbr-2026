import yasmin

from ..detector import HumanDetector
from ..tello import DroneTello
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT

class Return(State):

    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        if "tello" not in blackboard:
            yasmin.YASMIN_LOG_ERROR(
                "Tello not available..."
            )
            return ABORT

        tello: DroneTello = blackboard["tello"]
        return True
