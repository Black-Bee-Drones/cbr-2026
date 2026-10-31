from traceback import format_exc

from nectar.control import VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery import Config


class Takeoff(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        config: Config = blackboard.get("config")

        takeoff_height = config.takeoff_height
        YASMIN_LOG_INFO(f"Taking off to {takeoff_height}")

        try:
            input("\nArrancada do Mangalarga... Enter to proceed")
            success = drone.takeoff(takeoff_height, max_retries=5)

            if success:
                blackboard.set(
                    "takeoff_pose",
                    getattr(drone, "_takeoff_local", None) or drone.local_pose,
                )
                YASMIN_LOG_INFO("Successful takoff")
                return SUCCEED
            else:
                YASMIN_LOG_INFO("Takeoff failed")
                return CANCEL

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
