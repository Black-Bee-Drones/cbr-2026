import yasmin

from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT

import time

from ..tello import DroneTello
from ..hand_gesture_detector import (
    HAND_DETECTOR
)

from ..constants import (
    MAX_FRAMES_LANDED,
    LANDS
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
        


    def execute(self, blackboard: Blackboard):

        if "tello" not in blackboard:

            yasmin.YASMIN_LOG_ERROR(
                "Tello not available..."
            )

            return ABORT

        tello: DroneTello = blackboard["tello"]
        

        try:

            while True:

                frame = tello.get_frame()
                
                if frame is None:
                    continue
                
                detector = HAND_DETECTOR()
                
                result = detector.detect(frame)
                
                match result:
                    case [1, 1, 1, 1, 0, 0, 1, 1, 1, 1]:  # Landed gesture
                        self.frames_landed  +=1
                        if self.frames_landed >= MAX_FRAMES_LANDED:
                            
                            self.lands += 1
                            self.frames_landed = 0
                            tello.move_up(40)
                            
                        if self.lands >= LANDS:
                            return SUCCEED
                            
                    case [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]:  # Land
                        tello.land()

                    case [0, 0, 0, 1, 0, 0, 1, 0, 0, 0]:  # Up
                        tello.move_up(15)
                    case [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]:  # Down
                        tello.move_down(15)

                    case [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]:  # Forward
                        tello.move_forward(15)
                    case [1, 0, 0, 1, 1, 1, 1, 0, 0, 1]:  # Backward
                        tello.move_back(15)

                    case [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]:  # Left
                        tello.move_left(20)
                    case [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]:  # Right
                        tello.move_right(20)

                    case _:
                        continue
                      
        except Exception as e:
            yasmin.YASMIN_LOG_INFO(f"ERROR DUE TO: {e}")
            return ABORT

               