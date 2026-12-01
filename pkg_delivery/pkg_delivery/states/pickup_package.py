"""PICKUP_PACKAGE: visual servo over the package, land on its base, grab, take off.

Velocity commands center the drone over the package and align it with the
package OBB, with vz = 0. Once centered (Config.center_tolerance and
pickup_yaw_tolerance_deg) it descends at Config.descend_speed and lands below
landing_altitude, as the rules require the landing gear inside the base.
"""

from __future__ import annotations

from traceback import format_exc

from nectar.control import AltitudeSource, MavlinkDrone, MavrosDrone, MoveReference
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config
from pkg_delivery.navigation.approach import approach_and_land
from pkg_delivery.navigation.common import bb_get, hold, retakeoff


class PickupPackage(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        drone: MavlinkDrone | MavrosDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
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
                if altitude is not None and altitude < cfg.pickup_recovery_altitude:
                    YASMIN_LOG_WARN(
                        f"[PICKUP_PACKAGE] Detection lost, altitude from LiDAR: {altitude} m... Landing"
                    )
                    drone.land()
                else:
                    YASMIN_LOG_ERROR(
                        f"[PICKUP_PACKAGE] Approach failed, altitude from LiDAR: "
                        f"{altitude} m (recovery below {cfg.pickup_recovery_altitude} m)"
                    )
                    return ABORT

            drone.delay(1)
            if not drone.do_servo(
                aux_out=cfg.pwm_aux_out, pwm_value=cfg.pwm_value_close
            ):
                YASMIN_LOG_ERROR("[SERVO] Servo did not close")
                return ABORT

            drone.delay(cfg.gripper_wait_time + 0.5)

            if not drone.do_servo(
                aux_out=cfg.pwm_aux_out, pwm_value=cfg.pwm_value_neutral
            ):
                YASMIN_LOG_ERROR("[SERVO] Servo neutral failed")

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

            # DELIVER climbs with this yaw too, so a failed turn is not fatal.
            if not drone.move_to(
                yaw=cfg.deliver_yaw_deg, reference=MoveReference.TAKEOFF
            ):
                YASMIN_LOG_WARN(
                    f"[PICKUP_PACKAGE] Turn to {cfg.deliver_yaw_deg:g} deg failed"
                )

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
