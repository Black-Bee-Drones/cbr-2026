from traceback import format_exc

from nectar.control import VehicleDrone
from yasmin import YASMIN_LOG_ERROR, Blackboard, State

from pkg_delivery.navigation.common import bb_get, hold

END = "end"


class End(State):
    """Cleanup that tolerates a half-finished init: land if armed, close resources."""

    def __init__(self) -> None:
        super().__init__(outcomes=[END])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone | None = bb_get(blackboard, "drone")
        if drone is not None:
            try:
                if drone.is_armed:
                    hold(drone)
                    drone.land()
            except Exception as e:
                YASMIN_LOG_ERROR(f"[END] Cleanup land failed: {e}\n{format_exc()}")

        stop_debug = bb_get(blackboard, "stop_debug_handler")
        if stop_debug is not None:
            try:
                stop_debug()
            except Exception as e:
                YASMIN_LOG_ERROR(f"[END] Debug saver stop failed: {e}\n{format_exc()}")

        camera = bb_get(blackboard, "camera")
        if camera is not None:
            try:
                camera.close()
            except Exception as e:
                YASMIN_LOG_ERROR(f"[END] Camera close failed: {e}\n{format_exc()}")

        return END
