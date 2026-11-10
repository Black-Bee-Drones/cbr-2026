from math import isfinite
from traceback import format_exc
from typing import Union

from nectar.control import AltitudeSource, MavlinkDrone, MavrosDrone, MoveReference
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, RETRY, SUCCEED

from pkg_delivery.config import Config

NEXT_PACKAGE = "next_package"
PRECISION_RTL = "precision_rtl"
NORMAL_RTL = "normal_rtl"


class PrecisionDrop(State):
    """Release the package when the lidar reaches the configured drop height."""

    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, NEXT_PACKAGE, RETRY, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: Union[MavlinkDrone, MavrosDrone] = blackboard.get("drone")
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
                YASMIN_LOG_ERROR("Lidar height is unavailable or invalid for delivery.")
                return ABORT

            drop_height = config.pkg_drop_height
            tolerance = config.pkg_drop_height_tolerance
            if (
                not isfinite(drop_height)
                or drop_height < 0.0
                or not isfinite(tolerance)
                or tolerance < 0.0
            ):
                raise ValueError("Invalid delivery height or tolerance in Config.")
            if height > drop_height + tolerance:
                return RETRY

            if (
                type(config.pkg_catch_servo_aux_out) is not int
                or config.pkg_catch_servo_aux_out < 0
                or type(config.pkg_drop_servo_pwm) is not int
                or config.pkg_drop_servo_pwm <= 0
            ):
                raise ValueError("Invalid delivery servo parameters in Config.")

            if not drone.do_servo(
                aux_out=config.pkg_catch_servo_aux_out,
                pwm_value=config.pkg_drop_servo_pwm,
            ):
                YASMIN_LOG_ERROR("Failed to actuate the delivery servo.")
                return ABORT

            YASMIN_LOG_INFO(
                f"Package released at {height:.2f} m; delivery target: {drop_height:.2f} m."
            )
            used = list(blackboard.get("used_bases"))
            used.append(blackboard.get("target_base"))
            blackboard.set("used_bases", used)
            collected = list(blackboard.get("collected_packages"))
            collected.append(blackboard.get("target_package"))
            blackboard.set("collected_packages", collected)
            remaining = [
                index
                for index in range(len(blackboard.get("mapped_packages")))
                if index not in collected
            ]
            if remaining and len(used) < len(blackboard.get("mapped_bases")):
                blackboard.set("target_package", remaining[0])
                next_bases = [
                    index
                    for index in range(len(blackboard.get("mapped_bases")))
                    if index not in used
                ]
                blackboard.set("target_base", min(next_bases))
                return NEXT_PACKAGE
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"Package delivery failed: {format_exc()}")
            return ABORT
