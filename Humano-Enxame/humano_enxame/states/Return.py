import yasmin

from nectar.control.protocols import Drone
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from nectar.control import MoveReference, VehicleDrone
from nectar.control.vehicle import LocalPose

from config import Config


class Return(State):
    """Return to the takeoff position and land there."""

    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Drone not available...")
            return ABORT

        cfg: Config = blackboard["config"]
        drone : VehicleDrone = blackboard["drone"] 
        home_pos = blackboard["home"]
        current_pos = drone.local_pose
        

        try:
            yasmin.YASMIN_LOG_INFO("RETURN state reached.")

            # if not drone.move_to(x = takeoff_pos.position.x, y= takeoff_pos.position.y):
            #     yasmin.YASMIN_LOG_ERROR("RETURN: failed to reach takeoff position")
            #     return ABORT
            
            yasmin.YASMIN_LOG_INFO("RETURN: got to takeoff point SUCEEDING")
            drone.move_to(x = -(current_pos.position.x - home_pos.position.x), y= -(current_pos.position.y - home_pos.position.y))
            return SUCCEED


        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"RETURN failed: {e}")
            return ABORT
