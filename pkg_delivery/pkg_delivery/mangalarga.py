"""Phase 2 entry point: python3 -m pkg_delivery.mangalarga [--config default|sitl]."""

import sys
from traceback import format_exc

import nectar
import rclpy
import yasmin
from rclpy.utilities import remove_ros_args
from yasmin import Blackboard
from yasmin_ros import set_ros_loggers
from yasmin_ros.yasmin_node import YasminNode

from pkg_delivery.cli import parse_config
from pkg_delivery.mission_state_machine import PkgDeliveryMission


def mangalarga() -> None:
    # Before rclpy.init: --help and bad flags never start ROS.
    config = parse_config(remove_ros_args(sys.argv)[1:])

    rclpy.init()
    set_ros_loggers()

    executor = YasminNode.get_instance()._executor
    if executor is not None:
        nectar.use_executor(executor)

    blackboard = Blackboard()
    sm = None

    try:
        yasmin.YASMIN_LOG_INFO(f"Phase 2 config={config}")
        sm = PkgDeliveryMission(config)
        outcome = sm(blackboard=blackboard)
        yasmin.YASMIN_LOG_INFO(f"Outcome: {outcome}")

    except KeyboardInterrupt:
        if sm is not None and sm.is_running():
            sm.cancel_state()

    except Exception:
        yasmin.YASMIN_LOG_ERROR(f"Mission failed:\n{format_exc()}")

    finally:
        nectar.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    mangalarga()
