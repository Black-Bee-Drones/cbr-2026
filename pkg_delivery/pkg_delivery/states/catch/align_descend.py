from math import degrees, hypot, isfinite
from time import monotonic, sleep
from traceback import format_exc

from nectar.control import AltitudeSource, MoveReference, VehicleDrone
from nectar.control.pid import PIDController
from yasmin import Blackboard, State, YASMIN_LOG_ERROR, YASMIN_LOG_INFO
from yasmin_ros.basic_outcomes import ABORT, RETRY, SUCCEED, TIMEOUT

from pkg_delivery.config import Config


class Align(State):
    """Align and descend in steps until lidar height is within the zero tolerance."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, RETRY, ABORT, TIMEOUT])
        self._reset()

    def _reset(self) -> None:
        self._target_package = None
        self._start_time = None
        self._aligned_frames = 0
        self._pids = None

    @staticmethod
    def _height(drone: VehicleDrone) -> float:
        height = drone.get_altitude(AltitudeSource.LIDAR)
        if height is None or not isfinite(height) or height < 0.0:
            raise ValueError("Altura lidar indisponível ou inválida para a coleta.")
        return height

    @staticmethod
    def _at_zero(height: float, config: Config) -> bool:
        tolerance = config.pkg_grab_height_tolerance
        if not isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("Tolerância de altura da coleta inválida no Config.")
        return height <= tolerance

    def _descend(self, drone: VehicleDrone, config: Config, height: float) -> str:
        step = config.pkg_descend_step
        precision = config.pkg_descend_precision
        speed = config.pkg_descend_speed
        timeout = config.pkg_descend_timeout
        if (not all(isfinite(value) for value in (step, precision, speed, timeout))
                or step <= 0.0
                or precision <= 0.0 or speed <= 0.0 or timeout <= 0.0):
            raise ValueError("Parâmetros de descida do pacote inválidos no Config.")

        # Read the lidar throughout the descent so each command can stop at its target.
        next_height = max(0.0, height - step)
        YASMIN_LOG_INFO(f"Descendo de {height:.2f} m para {next_height:.2f} m após alinhar.")
        final_descent = height <= step
        start_time = monotonic()
        try:
            while True:
                height = self._height(drone)
                if self._at_zero(height, config):
                    return SUCCEED
                if not final_descent and height <= next_height + min(precision, step / 2):
                    return RETRY
                if monotonic() - start_time >= timeout:
                    return TIMEOUT
                drone.move_velocity(
                    vx=0.0, vy=0.0, vz=-speed, vyaw=0.0,
                    reference=MoveReference.BODY,
                )
                sleep(0.05)
        finally:
            drone.move_velocity()

    def execute(self, blackboard: Blackboard) -> str:
        drone = None
        try:
            drone: VehicleDrone = blackboard.get("drone")
            config: Config = blackboard.get("config")
            target_index = blackboard.get("target_package")
            target_x, target_y = blackboard.get("mapped_packages")[target_index]

            height = self._height(drone)
            if self._at_zero(height, config):
                drone.move_velocity()
                self._reset()
                return SUCCEED

            if blackboard.get("package_detection_failed"):
                drone.move_velocity()
                self._reset()
                return ABORT

            if self._start_time is None or self._target_package != target_index:
                self._reset()
                self._target_package = target_index
                self._start_time = monotonic()
                self._pids = (
                    PIDController(
                        kp=config.controller_pkg_p_xy,
                        ki=config.controller_pkg_i_xy,
                        kd=config.controller_pkg_d_xy,
                        output_limits=config.pkg_output_limits,
                        setpoint=0.0,
                    ),
                    PIDController(
                        kp=config.controller_pkg_p_xy,
                        ki=config.controller_pkg_i_xy,
                        kd=config.controller_pkg_d_xy,
                        output_limits=config.pkg_output_limits,
                        setpoint=0.0,
                    ),
                    PIDController(
                        kp=config.controller_pkg_yaw_kp,
                        ki=config.controller_pkg_i_xy,
                        kd=config.controller_pkg_d_xy,
                        output_limits=(-0.4, 0.4),
                        setpoint=0.0,
                    ),
                )

            if monotonic() - self._start_time >= config.pkg_centering_timeout:
                YASMIN_LOG_ERROR("Timeout na centralização do pacote.")
                drone.move_velocity()
                self._reset()
                return TIMEOUT

            package = blackboard.get("package_detection")
            blackboard.set("package_detection", None)
            local_pose = drone.local_pose.translation
            distance = hypot(local_pose[0] - target_x, local_pose[1] - target_y)
            if package is None or distance > config.pkg_rejection_radius_max:
                self._aligned_frames = 0
                for pid in self._pids:
                    pid.reset()
                drone.move_velocity()
                return RETRY

            error_x = package.center[0] - config.camera_width / 2
            error_y = package.center[1] - config.camera_height / 2
            # The OBB model reports its angle in radians.
            error_yaw = degrees(getattr(package, "angle", 0.0))

            if (abs(error_x) <= config.pkg_center_threshold_px
                    and abs(error_y) <= config.pkg_center_threshold_px
                    and abs(error_yaw) <= config.pkg_center_yaw_tolerance_deg):
                self._aligned_frames += 1
                drone.move_velocity()
                if self._aligned_frames >= config.pkg_center_required_frames:
                    YASMIN_LOG_INFO("Centralização do pacote confirmada.")
                    outcome = self._descend(drone, config, height)
                    self._reset()
                    return outcome
                return RETRY

            self._aligned_frames = 0
            pid_x, pid_y, pid_yaw = self._pids
            output_x = pid_x.update(error_x)
            output_y = pid_y.update(error_y)
            output_yaw = pid_yaw.update(error_yaw)
            drone.move_velocity(
                vx=-output_y,
                vy=-output_x,
                vz=0.0,
                vyaw=output_yaw,
                reference=MoveReference.BODY,
            )
            return RETRY

        except Exception:
            YASMIN_LOG_ERROR(f"Erro no controle do pacote: {format_exc()}")
            self._reset()
            if drone is not None:
                try:
                    drone.move_velocity()
                except Exception:
                    YASMIN_LOG_ERROR(format_exc())
            return ABORT
