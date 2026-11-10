# Main state machine that will control the drone
import rclpy
import yasmin
import nectar

from yasmin_ros import set_ros_loggers
from yasmin import StateMachine, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, FAIL, TIMEOUT, ABORT
from yasmin_ros.yasmin_node import YasminNode
from config import Config
from humano_enxame.states import (
    Initialize,
    Takeoff,
    Goto_human,
    HumanGuided,
    Return,
    Land,
)


class HE(StateMachine):
    def __init__(self, config : Config):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.add_state(
            "INITIALIZE",
            Initialize(config),
            transitions={SUCCEED:"TAKEOFF", ABORT:ABORT},
        )

        self.add_state(
            "TAKEOFF",
            Takeoff(),
            transitions={SUCCEED:"GOTO_HUMAN", ABORT:"LAND"},
        )

        self.add_state(
            "GOTO_HUMAN",
            Goto_human(),
            transitions={SUCCEED:"HUMAN_GUIDED", ABORT:"LAND"},
        )

        self.add_state(
            "HUMAN_GUIDED",
            # HumanGuided(
            #     detector_path=config.hand_detector_path,
            #     classifier_path=config.gesture_classifier_path
            # ),
            HumanGuided(),
            transitions={SUCCEED:"RETURN", ABORT:"LAND"},
        )

        self.add_state(
            "RETURN",
            Return(),
            transitions={SUCCEED:"LAND", ABORT:"LAND"},
        )

        self.add_state(
            "LAND",
            Land(),
            transitions={SUCCEED:SUCCEED, ABORT:ABORT},
        )

        self.set_start_state("INITIALIZE")
        
def main():
    if not rclpy.ok():
        rclpy.init()

    try:
        set_ros_loggers()
        nectar.use_executor(YasminNode.get_instance()._executor)

        cfg = Config()
        he_sm = HE(cfg)
        blackboard = Blackboard()

        try:
            final_outcome = he_sm(blackboard=blackboard)
            yasmin.YASMIN_LOG_INFO(final_outcome)

        except KeyboardInterrupt:
            if he_sm.is_running():
                he_sm.cancel_state()

            if "drone" in blackboard:
                drone = blackboard["drone"]
                try:
                    drone.move_velocity(0.0, 0.0, 0.0)
                except Exception as e:
                    yasmin.YASMIN_LOG_ERROR(f"Falha ao parar o drone: {e}")

                try:
                    if not drone.land():
                        yasmin.YASMIN_LOG_ERROR(
                            "O comando de pouso falhou ou expirou."
                        )
                except Exception as e:
                    yasmin.YASMIN_LOG_ERROR(f"Falha ao comandar pouso: {e}")

    finally:
        if rclpy.ok():
            rclpy.shutdown()
            
if (__name__ == "__main__"):
    main()
