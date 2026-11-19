import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from nectar.control import MavrosDrone, VehicleDrone
from nectar.control.vehicle import LocalPose

from config import Config

class Takeoff(State):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard):
        
        cfg: Config = blackboard["config"]
        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Drone not available...")
            return ABORT

        drone: MavrosDrone  = blackboard["drone"]

        try:
            input("Ta podendo voar?(vasco da gama quer um enter para voar) ")
            yasmin.YASMIN_LOG_INFO("Starting TAKEOFF...")

            if drone.takeoff(cfg.takeoff_height, max_retries=10, timeout=30.0, precision=0.2):
                yasmin.YASMIN_LOG_INFO("TAKEOFF completed.")
                drone.delay(2)
                return SUCCEED
            
            else:
                yasmin.YASMIN_LOG_INFO("TAKEOFF FAILED... ABORTING")
                return ABORT
            
            

        except KeyboardInterrupt:
            yasmin.YASMIN_LOG_INFO("ABORTING")
            return ABORT
        
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"TAKEOFF Failed: {e}")
            return ABORT