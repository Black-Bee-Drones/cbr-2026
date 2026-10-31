from math import isfinite
from traceback import format_exc

from nectar.control import AltitudeSource, MoveReference
from nectar.control.ardupilot.drone import ArduPilotDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, RETRY, SUCCEED

from pkg_delivery.config import Config


class PrecisionCatch(State):
    """Check the lidar zero tolerance, then move the catch servo."""

    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, RETRY, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: ArduPilotDrone = blackboard.get("drone")
            config: Config = blackboard.get("config")
            drone.move_velocity(
                vx=0.0,
                vy=0.0,
                vz=0.0,
                vyaw=0.0,
                reference=MoveReference.BODY,
            )

            height = drone.get_altitude(AltitudeSource.LIDAR)
            if height is None or not isfinite(height) or height < 0.0:
                YASMIN_LOG_ERROR("Lidar height is unavailable or invalid for pickup.")
                return ABORT

            tolerance = config.pkg_grab_height_tolerance
            if not isfinite(tolerance) or tolerance < 0.0:
                raise ValueError("Invalid pickup height tolerance in Config.")

            if height > tolerance:
                return RETRY

            if not drone.do_servo(
                aux_out=config.pkg_catch_servo_aux_out,
                pwm_value=config.pkg_catch_servo_pwm,
            ):
                YASMIN_LOG_ERROR("Failed to actuate the pickup servo.")
                return ABORT

            YASMIN_LOG_INFO("Pickup servo actuated within the zero-height tolerance.")
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"Package pickup failed: {format_exc()}")
            return ABORT
