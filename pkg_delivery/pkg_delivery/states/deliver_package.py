"""DELIVER_PACKAGE: fly to a free configured base, servo over its cross, land, release, take off.

Same visual servo as PICKUP_PACKAGE, tracking the YOLO "cross" class on the
base, without the yaw alignment (Config.deliver_yaw_deg is held). Base positions
are known in advance (Config.base_1..3).

With Config.blind_drop (--blind-drop, for a camera blocked by the carried
package) the drop is blind instead: stay on the configured base position, descend on
the lidar to blind_drop_altitude, release while hovering and climb back. With
Config.blind_drop_land (--blind-drop-land) it lands on the base position instead,
releases on the ground and re-takes off.
"""

from __future__ import annotations

from traceback import format_exc

from nectar.control import MavlinkDrone, MavrosDrone, MoveReference
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config
from pkg_delivery.navigation.approach import approach_and_land
from pkg_delivery.navigation.blind_drop import blind_descend
from pkg_delivery.navigation.common import bb_get, hold, retakeoff

NEXT_PACKAGE = "next_package"


class DeliverPackage(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[NEXT_PACKAGE, SUCCEED, ABORT, CANCEL])

    def execute(self, blackboard: Blackboard) -> str:
        drone: MavlinkDrone | MavrosDrone = blackboard.get("drone")
        cfg: Config = blackboard.get("config")
        bases = blackboard.get("mapped_bases")
        used: list[int] = list(blackboard.get("used_bases"))

        log = bb_get(blackboard, "detection_logger")
        if log is not None:
            log.start("deliver_package")
        try:
            free = [i for i in range(len(bases)) if i not in used]
            if not free:
                YASMIN_LOG_ERROR("[DELIVER_PACKAGE] No free delivery base")
                return SUCCEED
            index = min(free)
            base = bases[index]
            YASMIN_LOG_INFO(
                f"[DELIVER_PACKAGE] Base {index + 1} at "
                f"({base[0]:.2f}, {base[1]:.2f}, {base[2]:.2f})"
            )

            if not drone.move_to(
                z=cfg.map_altitude,
                yaw=cfg.deliver_yaw_deg,
                reference=MoveReference.TAKEOFF,
            ):
                YASMIN_LOG_ERROR("[DELIVER_PACKAGE] Failed to climb")
                return ABORT
            if not drone.move_to(
                x=base[0],
                y=base[1],
                z=cfg.map_altitude,
                yaw=cfg.deliver_yaw_deg,
                reference=MoveReference.TAKEOFF,
            ):
                YASMIN_LOG_ERROR("[DELIVER_PACKAGE] Failed to reach the base")
                return ABORT
            hold(drone)

            blind = cfg.blind_drop
            hover_drop = blind and not cfg.blind_drop_land
            if blind and cfg.blind_drop_land:
                YASMIN_LOG_INFO("[DELIVER_PACKAGE] Blind drop: landing on the base")
                if not drone.land():
                    YASMIN_LOG_ERROR("[DELIVER_PACKAGE] Land command failed")
                    return ABORT
            elif blind:
                YASMIN_LOG_INFO("[DELIVER_PACKAGE] Blind lidar drop")
                if not blind_descend(drone, cfg, blackboard.get("takeoff_pose"), base):
                    YASMIN_LOG_ERROR("[DELIVER_PACKAGE] Blind descent failed")
                    return ABORT
            else:
                lock = approach_and_land(blackboard, base, "cross", align_yaw=False)
                if lock is None:
                    YASMIN_LOG_ERROR("[DELIVER_PACKAGE] Approach failed")
                    return ABORT

            drone.delay(1)

            if not drone.do_servo(
                aux_out=cfg.pwm_aux_out,
                pwm_value=cfg.pwm_value_open,
            ):
                YASMIN_LOG_ERROR("[SERVO] Servo did not open")
                return ABORT

            drone.delay(cfg.gripper_wait_time)

            if not drone.do_servo(
                aux_out=cfg.pwm_aux_out, pwm_value=cfg.pwm_value_neutral
            ):
                YASMIN_LOG_ERROR("[SERVO] Servo neutral failed")

            used.append(index)
            blackboard.set("used_bases", used)
            blackboard.set("carrying", False)
            YASMIN_LOG_INFO(
                f"\033[1;34m[DELIVER_PACKAGE] Delivered {len(used)}/"
                f"{cfg.packages_to_deliver} at base {index + 1}\033[0;0m"
            )

            if hover_drop:
                # Still airborne over the base: climb back to the transit altitude.
                if not drone.move_to(
                    x=base[0],
                    y=base[1],
                    z=cfg.map_altitude,
                    yaw=cfg.deliver_yaw_deg,
                    reference=MoveReference.TAKEOFF,
                ):
                    YASMIN_LOG_ERROR("[DELIVER_PACKAGE] Failed to climb after the drop")
                    return ABORT
            elif not retakeoff(
                drone,
                cfg.retakeoff_height,
                cfg.takeoff_max_retries,
                blackboard.get("takeoff_pose"),
                cfg.retakeoff_timeout,
            ):
                YASMIN_LOG_ERROR("[DELIVER_PACKAGE] Re-takeoff failed")
                return CANCEL  # still on the base: END lands/disarms safely

            if len(used) < cfg.packages_to_deliver and len(used) < len(bases):
                return NEXT_PACKAGE
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            hold(drone)
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"[DELIVER_PACKAGE] failed:\n{format_exc()}")
            return ABORT

        finally:
            if log is not None:
                log.end()
