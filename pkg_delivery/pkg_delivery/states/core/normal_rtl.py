from traceback import format_exc

from nectar.control import MoveReference, VehicleDrone
from pkg_delivery.navigation.approach import approach_and_land
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED


class NormalRTL(State):
    """
    Yasmin state for performing a Return to Launch (RTL) sequence at a safe altitude.

    Ascends to the configured RTL altitude and triggers the vehicle's automated
    Return to Launch and landing procedure. Cleans up background debug threads upon completion.

    Blackboard Pull
    ---------------
    drone : VehicleDrone
        Active vehicle control interface.
    config : Config
        Global mission configuration instance containing `rtl_altitude`.
    stop_debug_handler : Callable, optional
        Function handle to gracefully terminate the asynchronous image logging handler.

    Blackboard Push
    ---------------
    None
    """

    def __init__(self) -> None:
        """
        Initialize the `NormalRTL` state and register possible outcomes.
        """
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])
        self.blackboard: Blackboard

    def execute(self, blackboard: Blackboard) -> str:
        """
        Execute the Return to Launch navigation and resource cleanup procedure.

        Detailed Logic
        --------------
        1. Retrieve the active `VehicleDrone` instance and global `Config` object from the blackboard.
        2. Extract `rtl_altitude` from `config`.
        3. Log ascent intent and command `drone.move_to(z=rtl_altitude)` to reach a safe altitude.
        4. Log RTL execution intent and trigger `drone.rtl(land=True)` to return to origin and land.
        5. Evaluate the return status of `drone.rtl(land=True)`:
           a. If `True`, log success and return `SUCCEED`.
           b. If `False`, log failure and return `CANCEL`.
        6. Catch any unhandled exceptions during execution, log the stack trace, and return `CANCEL`.
        7. Execute the `finally` block to invoke `stop_debug(blackboard)`, terminating
           image logging worker threads before exiting the state.

        Outcomes
        --------
        SUCCEED : str
            Returned when the vehicle successfully ascends, performs RTL, and completes landing.
        CANCEL : str
            Returned when `drone.rtl()` fails or when an unhandled exception is caught during execution.

        Parameters
        ----------
        blackboard : Blackboard
            Shared state machine data storage.

        Returns
        -------
        str
            State transition outcome (`SUCCEED` or `CANCEL`).
        """
        try:
            self.blackboard = blackboard
            drone: VehicleDrone = blackboard.get("drone")
            config = blackboard.get("config")

            rtl_altitude = config.rtl_height

            YASMIN_LOG_INFO(f"Ascending to {rtl_altitude}")
            drone.move_to(z=rtl_altitude, yaw=0, reference=MoveReference.TAKEOFF)

            YASMIN_LOG_INFO("Returning to launch location (Normal RTL)")
            drone.rtl(land=False)
            
            lock = approach_and_land(blackboard, target=(0, 0, rtl_altitude), detector="cross", align_yaw=False, offset_forward=-20.0)

            if lock is not None:
                YASMIN_LOG_INFO("Normal RTL execution successful")
                return SUCCEED

            YASMIN_LOG_INFO("Normal RTL execution failed")
            return CANCEL

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT

        finally:
            self.stop_debug()

    def stop_debug(self) -> None:
        """
        Safely invoke the background debug logging shutdown handler stored in the blackboard.
        """
        try:
            if self.blackboard.contains("stop_debug_handler"):
                self.blackboard.get("stop_debug_handler")()
        except Exception:
            YASMIN_LOG_ERROR(format_exc())
