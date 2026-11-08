import yasmin

from nectar.control import MavrosDrone
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT

class Land(State):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Drone não está disponível")
            return ABORT

        drone: MavrosDrone = blackboard["drone"]

        try:
            yasmin.YASMIN_LOG_INFO("LANDING")

            if drone.land():

                yasmin.YASMIN_LOG_INFO("LANDING completo")

                return SUCCEED

            else:
                return ABORT

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"LANDING falhou: {e}")

            return ABORT

