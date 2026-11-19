import math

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

        drone : VehicleDrone = blackboard["drone"]

        try:
            yasmin.YASMIN_LOG_INFO("RETURN state reached.")

            if "home_takeoff" in blackboard:
                drone.set_takeoff_position(blackboard["home_takeoff"])
            else:
                yasmin.YASMIN_LOG_WARN("RETURN: home takeoff origin not saved, using current takeoff position")

            self._debug_poses(drone, blackboard, "BEFORE")

            reached = drone.move_to(x=0.0, y=0.0, reference=MoveReference.TAKEOFF, precision=0.2)

            self._debug_poses(drone, blackboard, "AFTER")

            if not reached:
                yasmin.YASMIN_LOG_ERROR("RETURN: failed to reach takeoff position")
                return ABORT

            yasmin.YASMIN_LOG_INFO("RETURN: got to takeoff point SUCCEEDING")
            return SUCCEED


        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"RETURN failed: {e}")
            return ABORT

    @staticmethod
    def _fmt(pose) -> str:
        if pose is None:
            return "None"
        p = pose.position
        return f"(x={p.x:.3f}, y={p.y:.3f}, z={p.z:.3f}, yaw={math.degrees(pose.yaw):.1f}deg)"

    @staticmethod
    def _delta(a, b) -> str:
        if a is None or b is None:
            return "n/a"
        dx = a.position.x - b.position.x
        dy = a.position.y - b.position.y
        dz = a.position.z - b.position.z
        dyaw = math.degrees(math.atan2(math.sin(a.yaw - b.yaw), math.cos(a.yaw - b.yaw)))
        return (
            f"dx={dx:+.3f} dy={dy:+.3f} dz={dz:+.3f} "
            f"dist_xy={math.hypot(dx, dy):.3f}m dyaw={dyaw:+.1f}deg"
        )

    def _debug_poses(self, drone: VehicleDrone, blackboard: Blackboard, tag: str) -> None:
        try:
            home = blackboard["home_takeoff"] if "home_takeoff" in blackboard else None
            active = getattr(drone, "_takeoff_position", None)
            vision = drone.vision_pose
            local = drone.local_pose

            yasmin.YASMIN_LOG_INFO(f"[RTL DEBUG {tag}] saved home      : {self._fmt(home)}")
            yasmin.YASMIN_LOG_INFO(f"[RTL DEBUG {tag}] nectar takeoff  : {self._fmt(active)}")
            yasmin.YASMIN_LOG_INFO(f"[RTL DEBUG {tag}] vslam pose      : {self._fmt(vision)}")
            yasmin.YASMIN_LOG_INFO(f"[RTL DEBUG {tag}] ekf local pose  : {self._fmt(local)}")
            yasmin.YASMIN_LOG_INFO(f"[RTL DEBUG {tag}] vslam - home    : {self._delta(vision, home)}")
            yasmin.YASMIN_LOG_INFO(f"[RTL DEBUG {tag}] ekf - vslam     : {self._delta(local, vision)}")
        except Exception as e:
            yasmin.YASMIN_LOG_WARN(f"[RTL DEBUG {tag}] failed to log poses: {e}")
