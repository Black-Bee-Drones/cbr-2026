from traceback import format_exc

from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config
from pkg_delivery.navigation.common import hold
from pkg_delivery.navigation.frames import home_from_drone


class Takeoff(State):
    """Take off facing the wall, then step back/left and turn to face away from the maze.

    1. takeoff(takeoff_height); the first takeoff pose is the mission reference
       (`takeoff_pose`, restored after every re-takeoff on a base).
    2. move_to BODY (takeoff_offset_x, takeoff_offset_y, 0): 1 m back, 1 m left,
       same height and yaw.
    3. move_to BODY (0, 0, 0, yaw=map_yaw_deg): 90 degrees clockwise in place.

    Outcomes: SUCCEED, CANCEL (takeoff failed, still on the ground),
    ABORT (airborne but a move failed -> RTL).
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        config: Config = blackboard.get("config")

        try:
            home = home_from_drone(drone)
            if home is None:
                YASMIN_LOG_ERROR("[TAKEOFF] No vision pose to use as the takeoff reference")
                return CANCEL

            if config.confirm_takeoff:
                input("\nArrancada do Mangalarga... Enter to proceed")

            YASMIN_LOG_INFO(f"[TAKEOFF] Taking off to {config.takeoff_height} m")
            if not drone.takeoff(config.takeoff_height, max_retries=config.takeoff_max_retries):
                YASMIN_LOG_ERROR("[TAKEOFF] Takeoff failed")
                return CANCEL
            hold(drone)
            drone.set_takeoff_position(home)
            blackboard.set("takeoff_pose", home)
            YASMIN_LOG_INFO(
                f"[TAKEOFF] Reference = first takeoff ({home.position.x:.2f}, "
                f"{home.position.y:.2f}, {home.position.z:.2f}, yaw={home.yaw:.2f})"
            )

            YASMIN_LOG_INFO(
                f"[TAKEOFF] BODY move x={config.takeoff_offset_x} y={config.takeoff_offset_y}"
            )
            if not drone.move_to(
                x=config.takeoff_offset_x,
                y=config.takeoff_offset_y,
                z=0.0,
                reference=MoveReference.BODY,
            ):
                YASMIN_LOG_ERROR("[TAKEOFF] Offset move failed")
                return ABORT

            YASMIN_LOG_INFO(f"[TAKEOFF] BODY yaw {config.map_yaw_deg} deg")
            if not drone.move_to(
                x=0.0,
                y=0.0,
                z=0.0,
                yaw=config.map_yaw_deg,
                reference=MoveReference.BODY,
            ):
                YASMIN_LOG_ERROR("[TAKEOFF] Yaw move failed")
                return ABORT

            hold(drone)
            YASMIN_LOG_INFO("[TAKEOFF] Done")
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
