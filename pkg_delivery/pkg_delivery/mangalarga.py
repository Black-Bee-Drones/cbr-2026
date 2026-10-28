import rclpy
import yasmin
from yasmin import Blackboard, blackboard
from yasmin_ros import set_ros_loggers
from yasmin_ros.yasmin_node import YasminNode
import nectar
from pkg_delivery.mission_state_machine import PkgDeliveryMission

def mangalarga() -> None:
    rclpy.init()
    set_ros_loggers()

    executor = YasminNode.get_instance()._executor
    if executor is not None:
        nectar.use_executor(executor)

    blackboard = Blackboard()
    sm = None

    try:
        sm = PkgDeliveryMission()
        outcome = sm(blackboard=blackboard)
        yasmin.YASMIN_LOG_INFO(f"Outcome: {outcome}")

    except KeyboardInterrupt:
        if sm is not None and sm.is_running():
            sm.cancel_state()

    except Exception as e:
        yasmin.YASMIN_LOG_ERROR(f"Mission failed: {e}")

    finally:
        nectar.shutdown()
        rclpy.shutdown()

if __name__ == "__main__":
    mangalarga()

