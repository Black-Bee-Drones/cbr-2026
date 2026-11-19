# Main state machine that will control the drone
import argparse
from dataclasses import replace

import rclpy
import yasmin
import nectar

from yasmin_ros import set_ros_loggers
from yasmin import StateMachine, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, FAIL, TIMEOUT, ABORT
from yasmin_ros.yasmin_node import YasminNode
from config import Config
from states import (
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
            HumanGuided(config),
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
        
def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "sim", "s"}:
        return True
    if normalized in {"false", "0", "no", "nao", "não", "n"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Valor booleano inválido: {value!r}. Use true ou false."
    )



def _parse_config() -> tuple[Config, list[str]]:
    parser = argparse.ArgumentParser(
        description="Executa a maquina de estados HumanoEnxame"
    )

    parser.add_argument(
        "--sim_mode",
        type=_parse_bool,
        default=None,
        metavar="{true,false}"
    )

    parser.add_argument(
        "--pose_mode",
        type=_parse_bool,
        default=None,
        metavar="{true,false}"
    )

    parser.add_argument(
        "--takeoff_height",
        type=float,
        default=None
    )

    parser.add_argument(
        "--drone_y",
        "--drone_y_value",
        dest="drone_y_value",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--drone_x",
        "--drone_x_value",
        dest="drone_x_value",
        type=float,
        default=None,
    )
    
    parser.add_argument(
        "--c920",
        "--with_c920",
        dest="with_c920",
        type=_parse_bool,
        default=None,
        metavar="{true,false}"
    )

    args, ros_args = parser.parse_known_args()

    overrides = {
        name: value
        for name, value in vars(args).items()
        if value is not None
    }

    config = Config()

    return replace(config, **overrides), ros_args



def main():
    cfg, ros_args = _parse_config()
    input(f"config pose = {cfg.pose_mode}")
    input(f"numero de lands = {cfg.land_treshold}")
    input(f"c920 = {cfg.with_c920}")
    if not rclpy.ok():
        rclpy.init(args=ros_args)

    try:
        set_ros_loggers()
        nectar.use_executor(YasminNode.get_instance()._executor)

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
                            "pouso falhou."
                        )
                except Exception as e:
                    yasmin.YASMIN_LOG_ERROR(f"Falha ao pousar: {e}")

    finally:
        if rclpy.ok():
            rclpy.shutdown()
            
if (__name__ == "__main__"):
    main()
