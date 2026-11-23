"""PICKUP_PACKAGE: visual servo over the package, land on its base, grab, take off.

Velocity commands center the drone over the package and align it with the
package OBB, with vz = 0. Once centered (Config.center_tolerance and
pickup_yaw_tolerance_deg) it descends at Config.descend_speed and lands below
landing_altitude, as the rules require the landing gear inside the base.
"""

from __future__ import annotations

from traceback import format_exc

from nectar.actuators import StepperMotor
from nectar.control import AltitudeSource
from nectar.control.vehicle.drone import VehicleDrone
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config
from pkg_delivery.gripper import move_gripper
from pkg_delivery.navigation.approach import approach_and_land
from pkg_delivery.navigation.common import bb_get, hold, retakeoff


class PickupPackage(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        stepper: StepperMotor = blackboard.get("stepper")
        target = blackboard.get("target_package")

        log = bb_get(blackboard, "detection_logger")
        if log is not None:
            log.start("pickup_package")
        try:
            YASMIN_LOG_INFO(
                f"[PICKUP_PACKAGE] Approaching package at "
                f"({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f})"
            )
            lock = approach_and_land(
                blackboard, target, "package", align_yaw=cfg.pickup_align_yaw
            )
            if lock is None:
                altitude = drone.get_altitude(AltitudeSource.LIDAR)
                if altitude is not None and altitude < 0.5:
                    YASMIN_LOG_WARN(
                        f"[PICKUP_PACKAGE] Detection lost, altitude from LiDAR: {altitude} m... Landing"
                    )
                    drone.land()
                else:
                    YASMIN_LOG_ERROR("[PICKUP_PACKAGE] Approach failed")
                    return ABORT

            drone.delay(cfg.gripper_wait_time)
            if not move_gripper(
                stepper, cfg.stepper_close, cfg.stepper_rpm, "[PICKUP_PACKAGE]"
            ):
                return ABORT
            drone.delay(cfg.gripper_wait_time)
            YASMIN_LOG_INFO("[PICKUP_PACKAGE] Gripper closed")

            if not retakeoff(
                drone,
                cfg.retakeoff_height,
                cfg.takeoff_max_retries,
                blackboard.get("takeoff_pose"),
                cfg.retakeoff_timeout,
            ):
                YASMIN_LOG_ERROR("[PICKUP_PACKAGE] Re-takeoff failed")
                return CANCEL  # still on the base: END lands/disarms safely

            blackboard.set("carrying", True)
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            hold(drone)
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"[PICKUP_PACKAGE] failed:\n{format_exc()}")
            return ABORT

        finally:
            if log is not None:
                log.end()
