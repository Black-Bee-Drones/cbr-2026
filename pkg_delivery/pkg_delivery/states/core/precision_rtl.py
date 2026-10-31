from traceback import format_exc

from nectar.control import MoveReference, PIDController, VehicleDrone
from nectar.vision import ImageHandler
from rclpy.duration import Duration
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED, TIMEOUT
from yasmin_ros.yasmin_node import YasminNode

from pkg_delivery import Config


class PrecisionRTL(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED, TIMEOUT])
        self.node = YasminNode.get_instance()

    def execute(self, blackboard: Blackboard) -> str:
        try:
            blackboard.set("active_detector", "base")
            drone: VehicleDrone = blackboard.get("drone")
            camera: ImageHandler = blackboard.get("camera")
            config: Config = blackboard.get("config")

            pid_x: PIDController = blackboard.get("precision_rtl_pidx")
            pid_y: PIDController = blackboard.get("precision_rtl_pidy")
            pid_w: PIDController = blackboard.get("precision_rtl_pidw")

            self.start_state = self.node.get_clock().now()

            pid_x.reset()
            pid_y.reset()
            pid_w.reset()

            lost_count = 0

            target_cx = config.camera_width_center + config.camera_width_offset

            target_cy = config.camera_height_center + config.camera_height_offset

            YASMIN_LOG_INFO("Traveling to takeoff base")
            drone.move_to(
                x=0, y=0, z=config.rtl_height, reference=MoveReference.TAKEOFF
            )

            YASMIN_LOG_INFO("Center state started: beginning yaw alignment phase.")

            while True:
                detections = camera.take_photo(wait_for_new=True)[
                    "base_result"
                ].detections

                # Finds the detection closest to camera's center
                if detections:
                    cx, cy = min(
                        detections,
                        key=lambda d: (
                            (d.center[0] - target_cx) ** 2
                            + (d.center[1] - target_cy) ** 2
                        ),
                    ).center
                else:
                    cx, cy = None, None

                if cx is not None and cy is not None:
                    lost_count = 0

                    altitude = drone.get_altitude()

                    error_x = cy - target_cy
                    error_y = cx - target_cx
                    error_z = (
                        config.land_altitude - altitude
                        if altitude is not None
                        else None
                    )

                    if (
                        error_x**2 + error_y**2
                    ) <= config.precision_rtl_center_threshold_xy_sqrd:
                        output_z = config.precision_rtl_output_vz
                        if altitude is not None and altitude <= config.land_altitude:
                            YASMIN_LOG_INFO("Altitude settled, landing...")
                            drone.land()
                            return SUCCEED
                    else:
                        output_z = 0.0

                    output_x = pid_x.update(error_x)
                    output_y = pid_y.update(error_y)

                    YASMIN_LOG_INFO(
                        "Precision RTL log:\n"
                        f"Diff: x={error_x:.2f}, y={error_y:.2f}, z={error_z}\n"
                        f"Output: x={output_x:.2f}, y={output_y:.2f}, z={output_z:.2f}"
                    )

                    drone.move_velocity(vx=output_x, vy=output_y, vz=output_z)

                else:
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, duration=0.3)
                    YASMIN_LOG_INFO(
                        f"Lost detection ({lost_count}/{config.precision_rtl_lost_tolerance})."
                    )
                    lost_count += 1

                    if config.precision_rtl_lost_tolerance <= lost_count:
                        YASMIN_LOG_INFO("Lost detection exceeded.")
                        drone.move_velocity()
                        return ABORT

                if self.check_timeout(config):
                    YASMIN_LOG_ERROR("Timeout during yaw alignment.")
                    drone.move_velocity()
                    return TIMEOUT

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT

        finally:
            blackboard.set("active_detector", "none")

    def check_timeout(self, config: Config):
        now = self.node.get_clock().now()

        return now - self.start_state > Duration(seconds=config.precision_rtl_timeout)
