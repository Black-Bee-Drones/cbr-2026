"""Navigate to a mapped free base using the takeoff reference frame."""

from math import dist
from traceback import format_exc

from nectar.control import MoveReference
from yasmin import Blackboard, State, YASMIN_LOG_ERROR, YASMIN_LOG_INFO
from yasmin_ros.basic_outcomes import CANCEL, SUCCEED


class GoToDelivery(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone = blackboard.get("drone")
            config = blackboard.get("config")
            bases = blackboard.get("mapped_bases")
            used = blackboard.get("used_bases")
            package = blackboard.get("mapped_packages")[blackboard.get("target_package")]
            available = [index for index in range(len(bases)) if index not in used]
            if not available:
                YASMIN_LOG_ERROR("No mapped free base is available for delivery.")
                return CANCEL
            index = min(available, key=lambda candidate: dist(bases[candidate], package))
            x, y, _ = bases[index]
            drone.move_velocity()
            if not drone.move_to(z=config.takeoff_height, reference=MoveReference.TAKEOFF):
                return CANCEL
            if not drone.move_to(x=x, y=y, z=config.takeoff_height,
                                 reference=MoveReference.TAKEOFF):
                return CANCEL
            blackboard.set("target_base", index)
            YASMIN_LOG_INFO(f"Navigating to free base {index}: ({x:.2f}, {y:.2f}).")
            return SUCCEED
        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL
