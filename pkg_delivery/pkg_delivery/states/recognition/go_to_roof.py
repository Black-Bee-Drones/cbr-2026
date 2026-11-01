from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config


class GoToRoof(State):
    """
    Yasmin state for navigating the drone to the phase-4 roof target location.

    Blackboard Pull
    ---------------
    drone : VehicleDrone
        Active vehicle control interface.
    config : Config
        Global mission configuration instance containing `roof_x`, `roof_y`,
        and `takeoff_height`.

    Blackboard Push
    ---------------
    None
    """

    def __init__(self) -> None:
        """
        Initialize the `GoToRoof` state and register possible outcomes.
        """
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: VehicleDrone = blackboard.get("drone")
            config: Config = blackboard.get("config")

            # 1. Step back and Y alignment
            success = drone.move_to(
                x=config.roof_step_back_x,
                y=config.roof_y,
                z=config.map_altitude,
                reference=MoveReference.TAKEOFF,
            )
            if not success:
                YASMIN_LOG_ERROR("Failed to navigate to phase-4 roof")
                return ABORT

            # 2. Yaw and X axis alignment
            success = drone.move_to(
                x=config.roof_x,
                y=config.roof_y,
                z=config.map_altitude,
                yaw=-90.0,
                reference=MoveReference.TAKEOFF,
            )
            if not success:
                YASMIN_LOG_ERROR("Failed to navigate to phase-4 roof")
                return ABORT

            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL
