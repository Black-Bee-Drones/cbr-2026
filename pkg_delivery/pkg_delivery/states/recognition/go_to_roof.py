from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_INFO, Blackboard, State
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL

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
        super().__init__(outcomes=[SUCCEED, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        """
        Execute the phase-4 roof navigation pipeline.

        Detailed Logic
        --------------
        1. Retrieve `drone` and `config` instances from the blackboard.
        2. Zero out velocity commands across all axes via `drone.move_velocity()` to 
           ensure a clean baseline state before commencing position navigation.
        3. Log the target phase-4 roof coordinates `(config.roof_x, config.roof_y)`.
        4. Command the drone to move to `(x=config.roof_x, y=config.roof_y, z=config.takeoff_height)` 
           using `MoveReference.TAKEOFF`.
        5. If navigation completes successfully (`success == True`):
           a. Log successful navigation to the phase-4 roof.
           b. Return outcome `SUCCEED`.
        6. If navigation fails (`success == False`):
           a. Log navigation failure.
           b. Return outcome `CANCEL`.

        Outcomes
        --------
        SUCCEED : str
            Returned when the drone reaches the designated phase-4 roof position and altitude.
        CANCEL : str
            Returned when `drone.move_to()` returns `False`, indicating that position navigation 
            failed or was interrupted.

        Parameters
        ----------
        blackboard : Blackboard
            Shared state machine data storage.

        Returns
        -------
        str
            State transition outcome (`SUCCEED` or `CANCEL`).
        """
        drone: VehicleDrone = blackboard.get("drone")
        config: Config = blackboard.get("config")

        drone.move_velocity()

        YASMIN_LOG_INFO(f"Traveling to phase-4 roof at ({config.roof_x}x, {config.roof_y}y)")
        success = drone.move_to(
            x=config.roof_x,
            y=config.roof_y,
            z=config.takeoff_height,
            reference=MoveReference.TAKEOFF
        )

        if success:
            YASMIN_LOG_INFO("Successful phase-4 roof navigation")
            return SUCCEED

        YASMIN_LOG_INFO("Failed to navigate to phase-4 roof")
        return CANCEL

