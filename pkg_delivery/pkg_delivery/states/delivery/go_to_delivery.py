from traceback import format_exc

from nectar.control import MoveReference, VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL

from pkg_delivery.config import Config


class GoToDelivery(State):
    """
    Yasmin state for navigating the drone to a designated package delivery location.

    Blackboard Pull
    ---------------
    drone : VehicleDrone
        Active vehicle control interface.
    config : Config
        Global mission configuration instance containing `delivery_coords`.
    target_package : int
        Index of the current target delivery location.

    Blackboard Push
    ---------------
    target_package : int
        Updated index pointing to the next delivery location (clamped to max 3).
    """

    def __init__(self) -> None:
        """
        Initialize the `GoToDelivery` state and register possible outcomes.
        """
        super().__init__(outcomes=[SUCCEED, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        """
        Execute the delivery navigation task.

        Detailed Logic
        --------------
        1. Retrieve the active `VehicleDrone` instance, global `Config`, and current target
           package index (`current_base`) from the blackboard.
        2. Set the drone's velocity to zero invoking `drone.move_velocity()`.
        3. Extract the target coordinates `(x, y)` from `config.delivery_coords[current_base]`.
        4. Command the drone to move to `(x, y)` using `MoveReference.TAKEOFF`.
        5. Upon successful movement completion (`success == True`):
           a. Compute the next package index: `next_base = min(3, current_base + 1)`.
           b. Update `target_package` on the blackboard with `next_base`.
           c. Complete the pipeline execution and return `SUCCEED`.

        Outcomes
        --------
        SUCCEED : str
            Returned when navigation to the target location completes successfully.
            The `target_package` index is safely incremented and updated on the blackboard.
        CANCEL : str
            Returned when `drone.move_to()` returns `False` (navigation interrupted/failed)
            or when an unhandled exception is caught during execution.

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

        try:
            current_base = blackboard.get("target_package")
            success = drone.move_to(
                x=config.delivery_coords[current_base][0],
                y=config.delivery_coords[current_base][1],
                reference=MoveReference.TAKEOFF
            )

            if success:
                next_base = min(3, (current_base + 1))
                blackboard.set("target_package", next_base)
                return SUCCEED

            YASMIN_LOG_INFO("Delivery navigation failed.")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL

