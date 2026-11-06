"""Align over the selected package and descend in controlled steps."""

from math import degrees, dist, isfinite
from time import monotonic, sleep
from traceback import format_exc

from nectar.control import AltitudeSource, MoveReference, VehicleDrone
from nectar.control.pid import PIDController
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, RETRY, SUCCEED, TIMEOUT

from pkg_delivery.config import Config


class Align(State):
    """Center the selected package in the camera and descend to pickup height."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL, ABORT])

    @staticmethod
    def _height(drone: VehicleDrone) -> float:
        height = drone.get_altitude(AltitudeSource.LIDAR)
        if height is None or not isfinite(height) or height < 0.0:
            raise ValueError("Lidar height is unavailable or invalid for pickup.")
        return height

    @staticmethod
    def _at_pickup_height(height: float, config: Config) -> bool:
        tolerance = config.pkg_grab_height_tolerance
        if not isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("Invalid pickup height tolerance in Config.")
        return height <= tolerance

    @staticmethod
    def _descend_step(
        drone: VehicleDrone, config: Config, current_height: float
    ) -> str:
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

        target_height = max(0.0, current_height - step)
        final_step = current_height <= step
        started = monotonic()
        YASMIN_LOG_INFO(
            f"Descending from {current_height:.2f} m toward {target_height:.2f} m."
        )
        try:
            while True:
                height = Align._height(drone)
                if Align._at_pickup_height(height, config):
                    return SUCCEED
                if not final_step and height <= target_height + min(
                    precision, step / 2
                ):
                    return RETRY
                if monotonic() - started >= timeout:
                    YASMIN_LOG_ERROR("Timed out while descending toward the package.")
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
        drone: VehicleDrone | None = None
        try:
            drone = blackboard.get("drone")
            camera: ImageHandler = blackboard.get("camera")
            config: Config = blackboard.get("config")
            mapped_packages = blackboard.get("mapped_packages")
            if not isinstance(mapped_packages, list) or not mapped_packages:
                raise ValueError("No mapped packages are available for alignment.")

            blackboard.set("active_detector", "package")
            pid_x: PIDController = blackboard.get("align_pidx")
            pid_y: PIDController = blackboard.get("align_pidy")
            pid_yaw: PIDController = blackboard.get("align_pidw")
            for pid in (pid_x, pid_y, pid_yaw):
                pid.reset()

            if (
                type(config.pkg_center_required_frames) is not int
                or config.pkg_center_required_frames < 1
                or not isfinite(config.pkg_center_threshold_px)
                or config.pkg_center_threshold_px < 0.0
                or not isfinite(config.pkg_center_yaw_tolerance_deg)
                or config.pkg_center_yaw_tolerance_deg < 0.0
                or not isfinite(config.pkg_centering_timeout)
                or config.pkg_centering_timeout <= 0.0
            ):
                raise ValueError("Invalid package alignment parameters in Config.")

            aligned_frames = 0
            search_started = monotonic()
            target_position: tuple[float, float, float] | None = None
            max_target_distance = config.pkg_rejection_radius_max
            if not isfinite(max_target_distance) or max_target_distance <= 0.0:
                raise ValueError("Invalid package matching radius in Config.")

            while True:
                height = self._height(drone)
                if self._at_pickup_height(height, config):
                    drone.move_velocity()
                    return SUCCEED

                result = camera.take_photo(wait_for_new=True).get("pkg_result")
                detections = result if isinstance(result, list) else []

                # On the first frame, GoToPackage should have brought the target
                # close to the image center. Choose that detection and lock onto
                # its takeoff-frame position for the rest of alignment/descent.
                if detections and target_position is None:
                    detection, target_position = min(
                        detections,
                        key=lambda item: (
                            (item[0].center[0] - config.camera_width_center) ** 2
                            + (item[0].center[1] - config.camera_height_center) ** 2
                        ),
                    )
                    blackboard.set(
                        "target_package",
                        min(
                            range(len(mapped_packages)),
                            key=lambda index: dist(
                                mapped_packages[index], target_position
                            ),
                        ),
                    )

                candidates = (
                    [
                        (detection, position)
                        for detection, position in detections
                        if dist(position, target_position) <= max_target_distance
                    ]
                    if target_position is not None
                    else []
                )
                if not candidates:
                    aligned_frames = 0
                    pid_x.reset()
                    pid_y.reset()
                    pid_yaw.reset()
                    drone.move_velocity()
                    if monotonic() - search_started >= config.pkg_centering_timeout:
                        YASMIN_LOG_ERROR("Selected package was not detected in time.")
                        return ABORT
                    YASMIN_LOG_WARN("Selected package is not visible; waiting for it.")
                    continue

                detection, _ = min(
                    candidates,
                    key=lambda item: dist(item[1], target_position),
                )
                center_x, center_y = detection.center
                if not all(isfinite(value) for value in (center_x, center_y)):
                    raise ValueError("Package detection center is invalid.")

                error_x = center_x - config.camera_width_center
                error_y = center_y - config.camera_height_center
                angle = detection.angle
                angle_degrees = 90.0 if angle is None else degrees(angle) % 180.0
                yaw_error = abs(angle_degrees - 90.0)

                if (
                    abs(error_x) <= config.pkg_center_threshold_px
                    and abs(error_y) <= config.pkg_center_threshold_px
                    and yaw_error <= config.pkg_center_yaw_tolerance_deg
                ):
                    aligned_frames += 1
                    drone.move_velocity()
                    if aligned_frames >= config.pkg_center_required_frames:
                        outcome = self._descend_step(drone, config, height)
                        aligned_frames = 0
                        pid_x.reset()
                        pid_y.reset()
                        pid_yaw.reset()
                        search_started = monotonic()
                        if outcome == RETRY:
                            continue
                        if outcome == TIMEOUT:
                            return ABORT
                        return outcome
                    continue

                aligned_frames = 0
                output_x = pid_x.update(error_x)
                output_y = pid_y.update(error_y)
                output_yaw = pid_yaw.update(angle_degrees)
                drone.move_velocity(
                    vx=-output_y,
                    vy=-output_x,
                    vz=0.0,
                    vyaw=output_yaw,
                    reference=MoveReference.BODY,
                )

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(f"Package alignment failed: {format_exc()}")
            return ABORT

        finally:
            if drone is not None:
                try:
                    drone.move_velocity()
                except Exception:
                    YASMIN_LOG_ERROR(format_exc())
