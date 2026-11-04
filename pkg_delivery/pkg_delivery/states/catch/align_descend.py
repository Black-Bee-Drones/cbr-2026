from math import degrees, isfinite
from time import monotonic, sleep
from traceback import format_exc

from nectar.control import AltitudeSource, MoveReference, VehicleDrone
from nectar.control.pid import PIDController
from nectar.vision.camera.handler import ImageHandler
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, RETRY, SUCCEED, TIMEOUT

from pkg_delivery import meters_per_pixel, pixel_to_body
from pkg_delivery.config import Config
from pkg_delivery.states.delivery.precision_drop import NORMAL_RTL, PRECISION_RTL


class Align(State):
    """Align and descend in steps until lidar height is within the zero tolerance."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL, ABORT])
        super().__init__(outcomes=[SUCCEED, CANCEL, ABORT])
        self._reset()

    def _reset(self) -> None:
        self._target_package = None
        self._start_time = None
        self._aligned_frames = 0
        self._pids: list[PIDController] = []

    @staticmethod
    def _height(drone: VehicleDrone) -> float:
        height = drone.get_altitude(AltitudeSource.LIDAR)
        if height is None or not isfinite(height) or height < 0.0:
            raise ValueError("Lidar height is unavailable or invalid for pickup.")
        return height

    @staticmethod
    def _at_zero(height: float, config: Config) -> bool:
        tolerance = config.pkg_grab_height_tolerance
        if not isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("Invalid pickup height tolerance in Config.")
        return height <= tolerance

    def _descend(self, drone: VehicleDrone, config: Config, height: float) -> str:
        step = config.pkg_descend_step
        precision = config.pkg_descend_precision
        speed = config.pkg_descend_speed
        timeout = config.pkg_descend_timeout
        if (
            not all(isfinite(value) for value in (step, precision, speed, timeout))
            or step <= 0.0
            or precision <= 0.0
            or speed <= 0.0
            or timeout <= 0.0
        ):
            raise ValueError("Invalid package descent parameters in Config.")

        # Read the lidar throughout the descent so each command can stop at its target.
        next_height = max(0.0, height - step)
        YASMIN_LOG_INFO(
            f"Descending from {height:.2f} m to {next_height:.2f} m after alignment."
        )
        final_descent = height <= step
        start_time = monotonic()
        try:
            while True:
                height = self._height(drone)
                if self._at_zero(height, config):
                    return SUCCEED
                if not final_descent and height <= next_height + min(
                    precision, step / 2
                ):
                    return RETRY
                if monotonic() - start_time >= timeout:
                    return TIMEOUT
                drone.move_velocity(
                    vx=0.0,
                    vy=0.0,
                    vz=-speed,
                    vyaw=0.0,
                    reference=MoveReference.BODY,
                )
                sleep(0.05)
        finally:
            drone.move_velocity()

    def execute(self, blackboard: Blackboard) -> str:
        try:
            drone: VehicleDrone = blackboard.get("drone")
            camera: ImageHandler = blackboard.get("camera")
            drone: VehicleDrone = blackboard.get("drone")
            camera: ImageHandler = blackboard.get("camera")
            config: Config = blackboard.get("config")
            blackboard.set("active_detector", "package")
            pid_x = blackboard.get("align_pidx")
            pid_y = blackboard.get("align_pidy")
            pid_w = blackboard.get("align_pidw")

            pid_x.reset()
            pid_y.reset()
            pid_w.reset()

            while True:
                height = self._height(drone)
                if self._at_zero(height, config):
                    drone.move_velocity()
                    self._reset()
                    return SUCCEED
            blackboard.set("active_detector", "package")
            pid_x = blackboard.get("align_pidx")
            pid_y = blackboard.get("align_pidy")
            pid_w = blackboard.get("align_pidw")

            pid_x.reset()
            pid_y.reset()
            pid_w.reset()

            while True:
                height = self._height(drone)
                if self._at_zero(height, config):
                    drone.move_velocity()
                    self._reset()
                    return SUCCEED

                result = camera.take_photo(wait_for_new=True)["pkg_result"]  # type: ignore
                try:
                    detection, pkg = result[0]
                except Exception:
                    YASMIN_LOG_INFO("package lost")
                    continue

                pkg_x, pkg_y, _ = pkg
                pkg_w = degrees(detection.angle)

                forward, left = pixel_to_body(pkg_x, pkg_y, height, config)

                if (
                    forward < config.pkg_align_threshold_y
                    and left < config.pkg_align_threshold_x
                ):
                    YASMIN_LOG_INFO(
                        f"aligned to the package, descending at {config.catch_align_descend_vz} m/s"
                    )
                    drone.move_velocity(
                        vx=0.0,
                        vy=0.0,
                        vz=config.catch_align_descend_vz,
                        vyaw=0.0,
                    )

                    continue

                vx = pid_x.update(forward)
                vy = pid_y.update(left)
                vw = pid_w.update(pkg_w)
                YASMIN_LOG_INFO(f"forward: {forward} | left: {left}")
                YASMIN_LOG_INFO(f"vx = {-vx} | vy = {-vy} | vz = 0.0 | vw = {-vw}")

                drone.move_velocity(
                    vx=vx,
                    vy=vy,
                    vz=0.0,
                    vyaw=vw,
                )

        #     if blackboard.get("package_detection_failed"):
        #         drone.move_velocity()
        #         self._reset()
        #         if blackboard.get("collected_packages"):
        #             return PRECISION_RTL
        #         else:
        #             return NORMAL_RTL
        #
        #     if self._start_time is None or self._target_package != target_index:
        #         self._reset()
        #         self._target_package = target_index
        #         self._start_time = monotonic()
        #
        #     if monotonic() - self._start_time >= config.pkg_centering_timeout:
        #         YASMIN_LOG_ERROR("Package centering timed out.")
        #         drone.move_velocity()
        #         self._reset()
        #         return TIMEOUT
        #
        #     package = blackboard.get("package_detection")
        #     blackboard.set("package_detection", None)
        #     if package is None:
        #         self._aligned_frames = 0
        #         for pid in self._pids:
        #             pid.reset()
        #         drone.move_velocity()
        #         return RETRY
        #
        #     error_x = package.center[0] - config.camera_width / 2
        #     error_y = package.center[1] - config.camera_height / 2
        #     # The OBB model reports its angle in radians.
        #     error_yaw = degrees(getattr(package, "angle", 0.0))
        #
        #     if (
        #         abs(error_x) <= config.pkg_center_threshold_px
        #         and abs(error_y) <= config.pkg_center_threshold_px
        #         and abs(error_yaw) <= config.pkg_center_yaw_tolerance_deg
        #     ):
        #         self._aligned_frames += 1
        #         drone.move_velocity()
        #         if self._aligned_frames >= config.pkg_center_required_frames:
        #             YASMIN_LOG_INFO("Package centering confirmed.")
        #             outcome = self._descend(drone, config, height)
        #             self._reset()
        #             return outcome
        #         return RETRY
        #
        #     self._aligned_frames = 0
        #     pid_x, pid_y, pid_yaw = self._pids
        #     output_x = pid_x.update(error_x)
        #     output_y = pid_y.update(error_y)
        #     output_yaw = pid_yaw.update(error_yaw)
        #     drone.move_velocity(
        #         vx=-output_y,
        #         vy=-output_x,
        #         vz=0.0,
        #         vyaw=output_yaw,
        #         reference=MoveReference.BODY,
        #     )
        #     return RETRY
        #
        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"Package control failed: {format_exc()}")
            self._reset()
            if drone is not None:
                try:
                    drone.move_velocity()
                except Exception:
                    YASMIN_LOG_ERROR(format_exc())
            return ABORT
