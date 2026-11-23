import yasmin


from config import Config

from nectar.control import MavrosDrone, MoveReference
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED


class Goto_human(State):
    """Approach a person using simple move_to."""

    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        cfg : Config = blackboard["config"]
        
        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Drone not available...")
            return ABORT
        if "camera" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Camera not available")
            return ABORT
        
        drone: MavrosDrone = blackboard["drone"]
        camera = blackboard["camera"]

        try:
            yasmin.YASMIN_LOG_INFO(
                f"Drone doing yawl to the {'left' if cfg.with_c920 else 'right'}.."
            )
            reached = drone.move_to(
                yaw=cfg.axis_sign * -90.0,
                reference=MoveReference.BODY,
                timeout=15.0,
            )
            if not reached:
                yasmin.YASMIN_LOG_ERROR(f"Failed to yawl")
                return ABORT

            yasmin.YASMIN_LOG_INFO(f"Drone aligning on defined y = {cfg.axis_sign * cfg.drone_y_value} ")
            reached = drone.move_to(
                y=cfg.axis_sign * cfg.drone_y_value,
                reference=MoveReference.BODY,
                timeout=30,
            )
            if not reached:
                yasmin.YASMIN_LOG_ERROR(f"Failed to go to y, ABORTING")
                return ABORT

            
            yasmin.YASMIN_LOG_INFO(f"Drone aligning on defined x = {cfg.axis_sign * cfg.drone_x_value} ")
            reached = drone.move_to(
                x=cfg.axis_sign * cfg.drone_x_value,
                reference=MoveReference.BODY,
                timeout=30,
            )
            
            if not reached:
                yasmin.YASMIN_LOG_ERROR(f"Failed to go to x, ABORTING")
                return ABORT
        
            return SUCCEED

                
                

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Failed while approaching human: {e}")
            return ABORT

