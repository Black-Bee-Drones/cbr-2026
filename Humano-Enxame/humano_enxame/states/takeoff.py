import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from nectar.control import MavrosDrone, VehicleDrone
from nectar.control.vehicle import LocalPose
from nectar.control.vehicle.types import LocalTarget, Vec3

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

            if drone.takeoff(cfg.takeoff_height, max_retries=10, timeout=30.0, precision=0.35):
                yasmin.YASMIN_LOG_INFO("TAKEOFF completed.")

                if "home_takeoff" not in blackboard:
                    tp = getattr(drone, "_takeoff_position", None)
                    if not isinstance(tp, LocalTarget):
                        yasmin.YASMIN_LOG_ERROR("TAKEOFF: could not capture home takeoff origin")
                        return ABORT
                    blackboard["home_takeoff"] = LocalTarget(
                        position=Vec3(tp.position.x, tp.position.y, tp.position.z),
                        yaw=tp.yaw,
                    )
                    yasmin.YASMIN_LOG_INFO(
                        f"Saved home takeoff origin "
                        f"({tp.position.x:.2f}, {tp.position.y:.2f}, {tp.position.z:.2f})"
                    )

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