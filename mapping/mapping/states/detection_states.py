from typing import List, Tuple
import time
import math

import yasmin
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from nectar.ai import Detector, DetectionResult
from nectar.control import AltitudeSource, MoveReference, MavlinkDrone, PIDController
from nectar.vision import ImageHandler

from mapping.config import Config
from mapping.custom_types import VisitedBase, XY, XYZ

def pixel_to_takeoff_frame(altitude: float, drone_pose: Tuple, yaw, config: Config):
    #Function to get the relative position from takeoff
    #Copiando do Marco do indoor imav
    u = config.image_center_x       #TODO moço tem que colocar o trem da detecção aqui
    v = config.image_center_y       #TODO adicionar pixel point (ponto em px detectado)
    x_drone, y_drone = drone_pose   #TODO criar dps um utils pra colocar essas funcoes (ppm, pttf)
    altitude = altitude

    width = config.camera_width
    height = config.camera_height

    hfov = config.camera_fov_h
    vfov = config.camera_fov_v

    du_px = u - (width / 2.0)
    dv_px = (height / 2.0) - v

    dx_cam = dv_px * (math.tan(vfov / 2.0) * altitude) / (height / 2.0)
    dy_cam = du_px * (math.tan(hfov / 2.0) * altitude) / (width / 2.0)

    dx_world = dx_cam * math.cos(yaw) - dy_cam * math.sin(yaw)
    dy_world = dx_cam * math.sin(yaw) + dy_cam * math.cos(yaw)
    return (x_drone + dx_world, y_drone + dy_world)

def ppm(altitude: float, fov_deg: float, width: float):
    #PIXEL PER METER CALCULATION
    half_fov_rad = math.radians(fov_deg/2.0)
    return width / (2.0 * altitude * math.tan(half_fov_rad))

def emit_data(blackboard: Blackboard):
    pass

class CenterOnDetection(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

        controler_p_xy = 0.210
        controler_i_xy = 0.0012
        controler_d_xy = 0.0
        controler_output_limits_xy = (-0.44, 0.44)
        controler_integral_limits = (-0.10, 0.10)

        self.pid_x = PIDController(
            kp=controler_p_xy,
            ki=controler_i_xy,
            kd=controler_d_xy,
            output_limits=controler_output_limits_xy,
            integral_limits=controler_integral_limits,
        )

        self.pid_y = PIDController(
            kp=controler_p_xy,
            ki=controler_i_xy,
            kd=controler_d_xy,
            output_limits=controler_output_limits_xy,
            integral_limits=controler_integral_limits,
        )

    def execute(self, blackboard: Blackboard) -> str:
        required = ("drone", "detector", "image_handler", "config")
        if not all(k in blackboard and blackboard[k] is not None for k in required):
            yasmin.YASMIN_LOG_ERROR("Center: missing blackboard resources")
            return ABORT
        if (
            "current_detection" not in blackboard
            or blackboard["current_detection"] is None
        ):
            yasmin.YASMIN_LOG_ERROR("Center: no current_detection")
            return ABORT

        drone: MavlinkDrone = blackboard["drone"]
        detector: Detector = blackboard["detector"]
        handler: ImageHandler = blackboard["image_handler"]
        cfg: Config = blackboard["config"]
        detection = blackboard["current_detection"] #NOTE: Be sure about this one being right with the other states

        try:
            handler.open()
            warmup = cfg.detect_warmup_frames
            for i in range(warmup): #Takes the warmup frames
                frame = handler.take_photo()
                yasmin.YASMIN_LOG_INFO(
                    f"Center warmup {i + 1}/{warmup}"
                    + (" (no frame)" if frame is None else "")
                )

            if not self._phase1(blackboard, drone, detector, handler, cfg):
                return ABORT

            if not self._phase2(blackboard, drone, detector, handler, cfg):
                return ABORT

            return SUCCEED #Ending of CenterOnDetection

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Center failed: {e}")
            try:
                drone.move_velocity(0.0, 0.0, 0.0, 0.0)
            except Exception:
                pass
            return ABORT
        finally:
            try:
                handler.close()
            except Exception:
                pass

    def _pick(self, drone: MavlinkDrone, detector: Detector, handler: ImageHandler,
              cfg: Config, result: DetectionResult) -> Tuple: #Returns a tuple of x and y of the closest detection
        center_dist = float("inf") #Infinite number to be replaced

        for base in result.filter_by_class("base"):
            dist = math.hypot(abs(base.center[1]-cfg.image_center_x), abs(base.center[0]-cfg.image_center_y))
            #Distance to the center of the image
            if (dist < center_dist):
                center_dist = dist
                closer_x = base.center[1]
                closer_y = base.center[0]

        return (closer_x, closer_y)

    def _phase1(self, blackboard: Blackboard, drone: MavlinkDrone, detector: Detector,
                handler: ImageHandler, cfg: Config) -> bool:
        yasmin.YASMIN_LOG_INFO(
            f"Center phase 1 (hold altitude), "
            f"thresh={cfg.center_threshold_px:.0f}px, "
            f"confirm={cfg.center_confirm_frames}"
        )
        start = time.time()
        lost = 0
        centered_streak = 0
        altitude = cfg.search_alt

        while(time.time() - start < cfg.centering_timeout):
            alt = drone.get_altitude()
            frame = handler.take_photo()
            result = detector.detect(frame)

            #TODO: rodar função para guardar os frames anotados

            h, w = result.image.shape[:2]
            target_x, target_y = self._pick(drone, detector, handler, cfg, result)

            erro_x_pixel = target_x - w/2
            erro_y_pixel = target_y - h/2

            erro_x = erro_x_pixel / ppm(alt, cfg.camera_fov_h, cfg.camera_width)
            erro_y = erro_y_pixel / ppm(alt, cfg.camera_fov_v, cfg.camera_height)

            output_x = self.pid_x.update(erro_x)
            output_y = self.pid_y.update(erro_y)
            output_z = 0.0

            yasmin.YASMIN_LOG_INFO(f"Detection at: error_x={erro_x:.2f},"
                                   f"error_x_px={erro_x_pixel:.2f}, error_y={erro_y:.2f},"
                                   f"error_y_px={erro_y_pixel:.2f} output_x={output_x:.2f},"
                                   f"output_y={output_y:.2f}, drone_h={drone.get_altitude()}")

            drone.move_velocity(
                vx=output_x,
                vy=output_y,
                vz=output_z,
                vyaw=0.0
            )

            if (abs(erro_x_pixel) <= cfg.center_threshold_px and abs(erro_y_pixel) <= cfg.center_threshold_px):
                    yasmin.YASMIN_LOG_INFO("Phase 1 successfull, changing into phase 2...")
                    return True

        drone.move_velocity(0.0, 0.0, 0.0, 0.0)
        yasmin.YASMIN_LOG_ERROR("TIMEOUT for phase 1...")
        return False

    def _phase2(self, blackboard: Blackboard, drone: MavlinkDrone, detector: Detector,
                handler: ImageHandler, cfg: Config) -> bool:
        yasmin.YASMIN_LOG_INFO(
            f"Center Phase 2"
            f"Threshold: {cfg.center_threshold_px} ->"
            f"{cfg.center_phase2_threshold_px} near ground"
        )

        start = time.time()

        while time.time() - start < cfg.precision_landing_timeout:
            alt = drone.get_altitude()
            frame = handler.take_photo()
            result = detector.detect(frame)

            #TODO: rodar função para salvar os frames anotados

            h, w = result.image.shape[:2]
            target_x, target_y = self._pick(drone, detector, handler, cfg, result)

            erro_x_pixel = target_x - w/2
            erro_y_pixel = target_y - h/2

            erro_x = erro_x_pixel / ppm(alt, cfg.camera_fov_h, cfg.camera_width)
            erro_y = erro_y_pixel / ppm(alt, cfg.camera_fov_v, cfg.camera_height)
            erro_z = drone.get_altitude() - cfg.landing_altitude

            output_x = self.pid_x.update(erro_x)
            output_y = self.pid_y.update(erro_y)
            if (alt > cfg.center_alt):
                output_z = -0.3 if (abs(erro_x_pixel)<=cfg.center_threshold_px and abs(erro_y_pixel)<=cfg.center_threshold_px and erro_z >= 0) else 0.0
            else:
                output_z = -0.3 if (abs(erro_x_pixel)<=cfg.center_phase2_threshold_px and abs(erro_y_pixel)<=cfg.center_phase2_threshold_px and erro_z>=0) else 0.0

            yasmin.YASMIN_LOG_INFO(f"Detection at: error_x={erro_x:.2f},"
                                   f"error_x_px={erro_x_pixel:.2f}, error_y={erro_y:.2f},"
                                   f"error_y_px={erro_y_pixel:.2f} output_x={output_x:.2f},"
                                   f"output_y={output_y:.2f}, drone_h={drone.get_altitude()}")

            drone.move_velocity(
                vx=output_x,
                vy=output_y,
                vz=output_z,
                vyaw=0.0
            )

            if (alt <= cfg.landing_altitude):
                yasmin.YASMIN_LOG_INFO("Phase 2 Successfull!")
                return True


class LandAndWait(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        if "drone" not in blackboard or blackboard["drone"] is None or "config" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Drone or Config not in Blackboard...")
            return ABORT

        drone: MavlinkDrone = blackboard["drone"]
        cfg: Config = blackboard["config"]

        try:
            yasmin.YASMIN_LOG_INFO("Landing...")
            if not drone.land():
                return ABORT
            drone.delay(8.0)

            drone_x = drone.position.position.x
            drone_y = drone.position.position.y
            drone_z = drone.get_altitude(source=AltitudeSource.LIDAR)
            yaw = drone.position.yaw
            drone_pose = (drone_x, drone_y)

            x, y = pixel_to_takeoff_frame(drone_z, drone_pose, yaw, cfg)

            landing: VisitedBase = {
                "x": x,
                "y": y,
                "z": float(drone.get_altitude()), #NOTE: Be sure about the source of altitude
                "timestamp": time.time(),
            }

            visited: List[VisitedBase] = blackboard["visited_bases"]
            visited.append(landing)
            blackboard["visited_bases"] = visited

            max_bases: int = blackboard["max_bases_to_visit"]
            yasmin.YASMIN_LOG_INFO(
                f"Landed base {len(visited)}/{max_bases} "
                f"at ({x:.2f}, {y:.2f})"
            )
            drone.delay(cfg.land_wait_time) #NOTE: Can change this later
            return SUCCEED
        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Land failed: {e}")
            return ABORT