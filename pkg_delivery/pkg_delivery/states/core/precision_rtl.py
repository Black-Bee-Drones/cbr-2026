from rclpy.time import Time
from rclpy.duration import Duration

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, State, Blackboard, blackboard
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL, TIMEOUT
from yasmin_ros.yasmin_node import YasminNode

from nectar.control import MoveReference, VehicleDrone, PIDController, AltitudeSource
from nectar.vision import ImageHandler
from nectar.ai import Detector

from pkg_delivery import Config

class PrecisionRTL(State):
    def __init__(self, land_altitude:float) -> None:
        super().__init__(outcomes=[SUCCEED])
        self.node = YasminNode.get_instance()
        self.land_altitude = land_altitude

    def execute(self, blackboard:Blackboard) -> str:
        drone: VehicleDrone = blackboard.get("drone")
        camera: ImageHandler = blackboard.get("camera")
        config: Config = blackboard.get("config")

        pid_x: PIDController = blackboard.get("precision_rtl_pidx")
        pid_y: PIDController = blackboard.get("precision_rtl_pidy")
        pid_z: PIDController = blackboard.get("precision_rtl_pidz")
        pid_w: PIDController = blackboard.get("precision_rtl_pidw")

        self.start_state = self.node.get_clock().now()

        pid_x.reset()
        pid_y.reset()
        pid_z.reset()
        pid_w.reset()

        lost_count = 0

        YASMIN_LOG_INFO("Traveling to takeoff base")
        drone.move_to(
            x = 0,
            y = 0,
            z = config.rtl_height,
            yaw = None,
            reference=MoveReference.TAKEOFF
        )

        YASMIN_LOG_INFO('Center state started: beginning yaw alignment phase.')

        while True:
            now = self.node.get_clock().now()

            image, cx, cy, error_w = camera.take_photo(wait_for_new=True) # TODO: deal with the YOLO model after callback within Initialize, #type: ignore

            if cx is not None and cy is not None:
                error_w %= 90
                if error_w > 45:
                    error_w = abs(error_w - 90)

                    lost_count = 0

                    # NOTE: camera and pid axis orientation may be wrong
                    altitude = drone.get_altitude()
                    error_x = cy - config.camera_height/2
                    error_y = cx - config.camera_width/2
                    error_z = self.land_altitude - altitude if altitude is not None else None

                    if (error_x**2 + error_y**2) <= config.precision_rtl_center_threshold_xy_sqrd:
                        output_z = config.precision_rtl_output_vz
                        if altitude is not None and altitude <= self.land_altitude:
                            YASMIN_LOG_INFO('Altitude settled, landing...')
                            return SUCCEED
                    else:
                        output_z = 0

                    output_x = pid_x.update(error_x)
                    output_y = pid_y.update(error_y)
                    output_w = pid_w.update(error_w)

                    YASMIN_LOG_INFO(
                        "Precision RTL log:"
                        "Error (diff):"
                        f"x = {error_x}"
                        f"y = {error_y}"
                        f"z = {error_z}"
                        f"w = {error_w}"
                        ""
                        "Output:"
                        f"x = {output_x}"
                        f"y = {output_y}"
                        f"z = {output_z}"
                        f"w = {output_w}"
                    )

                    drone.move_velocity(
                        vx=output_x,
                        vy=output_y,
                        vz=output_z,
                        vyaw=output_w
                    )

            else:
                YASMIN_LOG_INFO(f'Lost detection ({lost_count}/{config.precision_rtl_lost_tolerance}).')
                lost_count += 1

                if config.precision_rtl_lost_tolerance <= lost_count:
                    YASMIN_LOG_INFO('Lost detection exceeded.')
                    drone.move_velocity()
                    return CANCEL

            if self.check_timeout(config):
                YASMIN_LOG_ERROR('Timeout during yaw alignment.')
                drone.move_velocity()
                return TIMEOUT

    def check_timeout(self, config: Config):
        now = self.node.get_clock().now()

        return now - self.start_state > Duration(seconds=config.precision_rtl_timeout)

