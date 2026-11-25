from traceback import format_exc

from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.navigation.approach import approach_and_land


class Rtl(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])
        self.blackboard: Blackboard

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        config = blackboard.get("config")

        try:
            rtl_altitude = config.rtl_height

            YASMIN_LOG_INFO(f"Ascending to {rtl_altitude}")
            drone.move_to(z=rtl_altitude, yaw=-90, reference=MoveReference.TAKEOFF)

            YASMIN_LOG_INFO("Returning to launch location (Normal RTL)")

            drone.rtl(land=False)

            drone.move_to(z=rtl_altitude, yaw=0, reference=MoveReference.TAKEOFF)

            lock = approach_and_land(
                blackboard,
                target=config.rtl_target,
                detector=config.cross_class_name,
                align_yaw=False,
                offset_forward=config.rtl_offset_forward,
                offset_left=config.rtl_offset_left,
            )

            if lock is not None:
                YASMIN_LOG_INFO("RTL execution successful")
                return SUCCEED

            YASMIN_LOG_INFO("RTL execution failed")
            return CANCEL

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT

        finally:
            self.stop_debug(blackboard)

    @staticmethod
    def stop_debug(blackboard: Blackboard) -> None:
        """
        Safely invoke the background debug logging shutdown handler stored in the blackboard.
        """
        try:
            if blackboard.contains("stop_debug_handler"):
                blackboard.get("stop_debug_handler")()
        except Exception:
            YASMIN_LOG_ERROR(format_exc())
