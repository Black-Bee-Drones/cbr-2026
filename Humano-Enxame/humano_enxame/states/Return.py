import yasmin

from nectar.control import MavrosDrone
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT


class Return(State):

    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Drone not available...")
            return ABORT

        drone: MavrosDrone = blackboard["drone"]

        try:
            yasmin.YASMIN_LOG_INFO("RETURN state reached.")

            drone.move_velocity(0, 0, 0)  # para o drone

            # TODO: voltar para a base de decolagem.
            # Precisa da posicao de casa (VSLAM). Por enquanto so para. NAO SEI MAIS SOLLIS SOCORRO

            yasmin.YASMIN_LOG_INFO("RETURN completed (placeholder).")

            return SUCCEED

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"RETURN failed: {e}")
            return ABORT
