from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, Blackboard, State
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
        """
        Execute the phase-4 roof navigation pipeline.

        Detailed Logic
        --------------
        1. Retrieve `drone` and `config` instances from the blackboard.
        2. Log the target phase-4 roof coordinates `(config.roof_x, config.roof_y)`.
        3. Command the drone to move to `(x=config.roof_x, y=config.roof_y, z=config.takeoff_height)`
           using `MoveReference.TAKEOFF`.
        4. If navigation completes successfully (`success == True`):
           a. Log successful navigation to the phase-4 roof.
           b. Return outcome `SUCCEED`.
        5. If navigation fails (`success == False`):
           a. Log navigation failure.
           b. Return outcome `ABORT`.

        Outcomes
        --------
        SUCCEED : str
            Returned when the drone reaches the designated phase-4 roof position and altitude.
        ABORT : str
            Returned when `drone.move_to()` returns `False`, indicating that position navigation
            failed or was interrupted.

        Parameters
        ----------
        blackboard : Blackboard
            Shared state machine data storage.

        Returns
        -------
        str
            State transition outcome (`SUCCEED` or `ABORT`).
        """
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
