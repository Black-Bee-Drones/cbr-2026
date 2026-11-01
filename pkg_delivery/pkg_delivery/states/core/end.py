from nectar.control import VehicleDrone
from nectar.vision.camera.handler import ImageHandler
from yasmin import Blackboard, State

END = "end"


class End(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[END])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: VehicleDrone = blackboard.get("drone")
            camera: ImageHandler = blackboard.get("camera")
            blackboard.get("stop_debug_handler")()

            drone.land()

            camera.close()

            return END

        except Exception:
            return END
