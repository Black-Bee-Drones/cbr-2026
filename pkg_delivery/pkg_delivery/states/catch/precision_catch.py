from math import isfinite
from traceback import format_exc

from nectar.control import AltitudeSource, MoveReference
from nectar.control.ardupilot.drone import ArduPilotDrone
from yasmin import Blackboard, State, YASMIN_LOG_ERROR, YASMIN_LOG_INFO
from yasmin_ros.basic_outcomes import ABORT, RETRY, SUCCEED

from pkg_delivery.config import Config


class PrecisionCatch(State):
    """Check the lidar zero tolerance, then move the catch servo."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, RETRY, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: ArduPilotDrone = blackboard.get("drone")
            config: Config = blackboard.get("config")
            drone.move_velocity(
                vx=0.0, vy=0.0, vz=0.0, vyaw=0.0,
                reference=MoveReference.BODY,
            )

            height = drone.get_altitude(AltitudeSource.LIDAR)
            if height is None or not isfinite(height) or height < 0.0:
                YASMIN_LOG_ERROR("Altura lidar indisponível ou inválida para a coleta.")
                return ABORT
            tolerance = config.pkg_grab_height_tolerance
            if not isfinite(tolerance) or tolerance < 0.0:
                raise ValueError("Tolerância de altura da coleta inválida no Config.")
            if height > tolerance:
                return RETRY

            if (type(config.pkg_catch_servo_aux_out) is not int or config.pkg_catch_servo_aux_out < 0
                    or type(config.pkg_catch_servo_pwm) is not int or config.pkg_catch_servo_pwm <= 0):
                raise ValueError("Parâmetros do servo de coleta inválidos no Config.")

            if not drone.do_servo(aux_out=config.pkg_catch_servo_aux_out, pwm_value=config.pkg_catch_servo_pwm):
                YASMIN_LOG_ERROR("Falha ao acionar o servo de coleta.")
                return ABORT

            YASMIN_LOG_INFO("Servo de coleta acionado dentro da tolerância de altura zero.")
            return SUCCEED

        except Exception:
            YASMIN_LOG_ERROR(f"Erro na coleta do pacote: {format_exc()}")
            return ABORT
