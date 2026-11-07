import time
import yasmin

from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT


from nectar.control import (
    MavrosDrone,
        MoveReference
)

from ..hand_gesture_detector import (
    HAND_DETECTOR
)

from ..constants import (
    MAX_FRAMES_LANDED,
    LANDS,
    SECONDS_HOLD_GESTURE
)


class HumanGuided(State):

    def __init__(self):

        super().__init__(
            outcomes=[
                SUCCEED,
                ABORT
            ]
        )

        self.lands = 0
        self.frames_landed = 0
        self.return_start = None



    def execute(self, blackboard: Blackboard):

        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR(
                "Drone not available..."
            )
            return ABORT

        drone: MavrosDrone = blackboard["drone"]

        if "camera" not in blackboard:
            yasmin.YASMIN_LOG_ERROR(
                "Camera not available"
            )
            return ABORT

        camera = blackboard["camera"]


        try:

            while True:

                frame = camera.take_photo()

                if frame is None:
                    continue

                detector = HAND_DETECTOR()

                result = detector.detect(frame)

                if result == [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]:
                    drone.move_velocity(0, 0, 0) # ele vai ficar parado esperandoos 2s p confirmar o gesto

                    if self.return_start is None:
                        self.return_start = time.monotonic()
                        yasmin.YASMIN_LOG_INFO("RETURN gesture detected")

                    elif time.monotonic() - self.return_start >= SECONDS_HOLD_GESTURE:
                        yasmin.YASMIN_LOG_INFO('RETURN confirmed')
                        return SUCCEED

                    continue

                self.return_start = None

                match result:
                    case [1, 1, 1, 1, 0, 0, 1, 1, 1, 1]:  # Landed gesture
                        self.frames_landed  +=1
                        if self.frames_landed >= MAX_FRAMES_LANDED:
                            self.lands += 1
                            self.frames_landed = 0
                            drone.move_to(x=0, y=0, z=1, reference=MoveReference.BODY) #sobe para demonstrar que contabilizou
                            drone.delay(2)

                        if self.lands >= LANDS:
                            drone.move_to(x=0, y=0, z=1, reference=MoveReference.BODY) #sobe um pouco antes de ir para return     
                            drone.delay(2)
                            return SUCCEED
                            
                    case [0, 0, 0, 1, 0, 0, 1, 0, 0, 0]:  # Up
                        drone.move_velocity(0, 0, 0.10)
                    case [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]:  # Down
                        drone.move_velocity(0, 0, -0.10)

                    case [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]:  # Forward
                        drone.move_velocity(0.30, 0, 0)

                    case [1, 0, 0, 1, 1, 1, 1, 0, 0, 1]:  # Backward
                        drone.move_velocity(-0.30, 0, 0)

                    case [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]:  # Left
                        drone.move_velocity(0, 0.20, 0)
                    case [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]:  # Right
                        drone.move_velocity(0.20, 0, 0)

                    case [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]: # yawl left
                        drone.move_velocity(vyaw=-0.25*3.14)

                    case [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]: # yawl right
                        drone.move_velocity(vyaw=0.25*3.14)

                    case _:
                        drone.move_velocity(0, 0, 0) #fica parado caso perca detecção
                        continue
                      
        except Exception as e:
            yasmin.YASMIN_LOG_INFO(f"ERROR DUE TO: {e}")
            return ABORT

               