"""Align with the mapped free base and descend to the delivery height."""

from math import dist, isfinite
from time import monotonic, sleep
from traceback import format_exc

from nectar.control import AltitudeSource, MoveReference
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, RETRY, SUCCEED, TIMEOUT

from pkg_delivery.states.recognition.mapping_utils import detect_takeoff_objects


class DetectDeliveryBase(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, RETRY, SUCCEED, TIMEOUT])
        self._start_time = None
        self._aligned_frames = 0

    def execute(self, blackboard: Blackboard) -> str:
        drone = None
        try:
            drone = blackboard.get("drone")
            camera = blackboard.get("camera")
            config = blackboard.get("config")
            detector = blackboard.get("base_detector")
            target = blackboard.get("mapped_bases")[blackboard.get("target_base")]
            takeoff_pose = blackboard.get("takeoff_pose")
            if self._start_time is None:
                self._start_time = monotonic()
            if monotonic() - self._start_time > config.pkg_centering_timeout:
                self._start_time = None
                drone.move_velocity()
                return TIMEOUT
            height = drone.get_altitude(AltitudeSource.LIDAR)
            if height is None or not isfinite(height) or height < 0:
                raise ValueError("Invalid lidar height for delivery.")
            if height <= config.pkg_drop_height + config.pkg_drop_height_tolerance:
                drone.move_velocity()
                self._start_time = None
                return SUCCEED

            camera.image_processing_callback = lambda frame: detect_takeoff_objects(
                frame,
                detector,
                drone,
                takeoff_pose,
                config,
                class_name=config.base_class_name,
                confidence=config.base_yolo_conf,
                # Reutiliza o Z mapeado: perto da base, sua caixa pode
                # sair da imagem e deixar de servir para estimar distância.
                surface_height_m=target[2],
            )
            camera.open()
            objects = camera.take_photo()
            nearby = [
                base
                for base, position in (objects or [])
                if dist(position, target) <= config.pkg_rejection_radius_max
            ]
            if not nearby:
                self._aligned_frames = 0
                drone.move_velocity()
                return RETRY
            base = min(
                nearby,
                key=lambda item: dist(
                    item.center,
                    (config.camera_width / 2, config.camera_height / 2),
                ),
            )
            error_x = base.center[0] - config.camera_width / 2
            error_y = base.center[1] - config.camera_height / 2
            if (
                abs(error_x) > config.delivery_base_align_threshold_x
                or abs(error_y) > config.delivery_base_align_threshold_y
            ):
                self._aligned_frames = 0
                low, high = config.pkg_output_limits
                vx = max(low, min(high, -config.controller_pkg_p_xy * error_y))
                vy = max(low, min(high, -config.controller_pkg_p_xy * error_x))
                drone.move_velocity(
                    vx=vx, vy=vy, vz=0.0, vyaw=0.0, reference=MoveReference.BODY
                )
                return RETRY
            drone.move_velocity()
            self._aligned_frames += 1
            if self._aligned_frames < config.pkg_center_required_frames:
                return RETRY
            self._aligned_frames = 0
            next_height = max(config.pkg_drop_height, height - config.pkg_descend_step)
            deadline = monotonic() + config.pkg_descend_timeout
            try:
                while monotonic() < deadline:
                    current = drone.get_altitude(AltitudeSource.LIDAR)
                    if current is None or not isfinite(current) or current < 0:
                        raise ValueError("Lidar unavailable during delivery descent.")
                    if (
                        current
                        <= config.pkg_drop_height + config.pkg_drop_height_tolerance
                    ):
                        self._start_time = None
                        return SUCCEED
                    if current <= next_height + config.pkg_descend_precision:
                        return RETRY
                    drone.move_velocity(
                        vx=0.0,
                        vy=0.0,
                        vz=-config.pkg_descend_speed,
                        vyaw=0.0,
                        reference=MoveReference.BODY,
                    )
                    sleep(0.05)
            finally:
                drone.move_velocity()
            self._start_time = None
            return TIMEOUT

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            if drone is not None:
                drone.move_velocity()
            self._start_time = None
            return ABORT
