import yasmin

from nectar.control import MavrosDrone, MoveReference
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT

from ..constants import (
    RETURN_SAFE_HEIGHT_M,
    RETURN_MIN_AIRBORNE_M,
    RETURN_PRECISION_M,
    RETURN_TIMEOUT_S,
)


class Return(State):
    """Sobe até uma altura segura e vai até (0, 0) em cima da base de decolagem.
    O pouso é feito pelo estado LAND."""

    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Drone not available...")
            return ABORT

        drone: MavrosDrone = blackboard["drone"]

        try:
            yasmin.YASMIN_LOG_INFO("RETURN state reached.")
            drone.move_velocity(0, 0, 0)  # para o drone

            pose = drone.position
            if pose is None:
                yasmin.YASMIN_LOG_ERROR("RETURN: sem posição do VSLAM")
                return ABORT

            pos = pose.position
            yasmin.YASMIN_LOG_INFO(
                f"RETURN: posição atual x={pos.x:.2f} y={pos.y:.2f} z={pos.z:.2f}"
            )

            if pos.z < RETURN_MIN_AIRBORNE_M:
                yasmin.YASMIN_LOG_ERROR("RETURN: drone parece estar no chão")
                return ABORT

            # 1) Sobe na vertical até a altura segura (nunca desce aqui)
            target_z = max(pos.z, RETURN_SAFE_HEIGHT_M)
            yasmin.YASMIN_LOG_INFO(f"RETURN: subindo para {target_z:.2f} m")
            reached = drone.move_to(
                z=target_z,
                reference=MoveReference.TAKEOFF,
                timeout=RETURN_TIMEOUT_S,
                precision=RETURN_PRECISION_M,
            )
            if not reached:
                yasmin.YASMIN_LOG_ERROR("RETURN: não chegou na altura segura")
                return ABORT

            # 2) Vai na horizontal até (0, 0), mantendo a altura
            yasmin.YASMIN_LOG_INFO("RETURN: indo para cima da base (0, 0)")
            reached = drone.move_to(
                x=0.0,
                y=0.0,
                z=target_z,
                reference=MoveReference.TAKEOFF,
                timeout=RETURN_TIMEOUT_S,
                precision=RETURN_PRECISION_M,
            )
            if not reached:
                yasmin.YASMIN_LOG_ERROR("RETURN: não chegou em cima da base")
                return ABORT

            pose = drone.position
            if pose is not None:
                p = pose.position
                yasmin.YASMIN_LOG_INFO(
                    f"RETURN: chegou. x={p.x:.2f} y={p.y:.2f} z={p.z:.2f}"
                )

            yasmin.YASMIN_LOG_INFO("RETURN completed.")
            return SUCCEED

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"RETURN failed: {e}")
            return ABORT