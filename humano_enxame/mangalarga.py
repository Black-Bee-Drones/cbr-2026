# Main state machine that will control the drone
import rclpy
import yasmin
from yasmin_ros import set_ros_loggers
from yasmin import StateMachine
from yasmin_ros.basic_outcomes import SUCCEED, FAIL, TIMEOUT, ABORT
from yasmin_ros.yasmin_node import YasminNode

from .states import (
    Initialize,
    Takeoff,
    Goto_human,
    HumanGuided,
    Return,
    Land,
)


class HE(StateMachine):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.add_state(
            "INITIALIZE",
            Initialize(),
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
            transitions={SUCCEED:"HUMAN_GUIDED", FAIL:"LAND", TIMEOUT:"LAND", ABORT:"LAND"},
        )

        self.add_state(
            "HUMAN_GUIDED",
            HumanGuided(),
            transitions={SUCCEED:"RETURN", ABORT:"LAND", TIMEOUT: "LAND"},
        )

        self.add_state(
            "RETURN",
            Return(),
            transitions={SUCCEED:SUCCEED, ABORT:"LAND", TIMEOUT: "LAND"},
        )

        #NOTE talvez criar novo estado aqui

        self.add_state(
            "LAND",
            Land(),
            transitions={SUCCEED:SUCCEED, ABORT:ABORT},
        )

        self.set_start_state("INITIALIZE")

def main():
    rclpy.init()

    set_ros_loggers()

    #nectar.use_executor(YasminNode.get_instance()._executor) --> acredito que posso rodar com executor do ROS

    he_sm = HE()

    try:
        final_outcome = he_sm()
        yasmin.YASMIN_LOG_INFO(final_outcome)
    except KeyboardInterrupt:
        if he_sm.is_running():
            he_sm.cancel_state()
    
    if rclpy.ok():
        rclpy.shutdown()

if (__name__ == "__main__"):
    main()
