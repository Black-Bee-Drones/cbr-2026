from typing import List, Tuple
import time
import math

import cv2
import numpy as np

import yasmin
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED

from nectar.ai import Detector, DetectionResult
from nectar.control import AltitudeSource, MoveReference, MavlinkDrone, PIDController
from nectar.vision import ImageHandler

from mapping.config import Config
from mapping.custom_types import VisitedBase, XY, XYZ
from mapping import FrameSaver

def pixel_to_takeoff_frame(altitude: float, drone_pose: Tuple, yaw, config: Config):
    #Function to get the relative position from takeoff
    #Copiando do Marco do indoor imav
    u = config.image_center_x
    v = config.image_center_y
    x_drone, y_drone = drone_pose   #TODO criar dps um utils pra colocar essas funcoes (ppm, pttf)
    altitude = altitude

    width = config.camera_width
    height = config.camera_height

    hfov = math.radians(config.camera_fov_h)   # graus -> radianos
    vfov = math.radians(config.camera_fov_v)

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
    return width / (2.0 * max(altitude, 0.1) * math.tan(half_fov_rad))

def draw_telemetry_overlay(img: np.ndarray, t: dict, out_limit: float = 0.44,
                           arrow_px: int = 80) -> np.ndarray:
    """Returns a copy of `img` with the centering telemetry drawn on it.

    Keys in `t`: phase, alt, found, target_x, target_y, err_x_px, err_y_px,
    err_x_m, err_y_m, out_x, out_y, out_z
    """
    out = img.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2  # setpoint = center of the camera

    yellow = (0, 255, 255)
    red = (0, 0, 255)
    cyan = (255, 255, 0)
    magenta = (255, 0, 255)
    white = (255, 255, 255)

    # setpoint (camera center)
    cv2.drawMarker(out, (cx, cy), yellow, cv2.MARKER_CROSS, 30, 2)
    cv2.circle(out, (cx, cy), 6, yellow, 1)

    # base position + error vector (camera center -> bounding box center)
    if t["found"]:
        tx, ty = int(round(t["target_x"])), int(round(t["target_y"]))
        cv2.circle(out, (tx, ty), 8, red, 2)
        cv2.arrowedLine(out, (cx, cy), (tx, ty), red, 2, tipLength=0.15)
        cv2.line(out, (cx, cy), (tx, cy), cyan, 1)  # x error
        cv2.line(out, (tx, cy), (tx, ty), cyan, 1)  # y error

    # PID output arrow (image-x <- pid_x, image-y <- pid_y)
    lim = max(out_limit, 1e-6)
    ax = int(np.clip(t["out_x"] / lim, -1.0, 1.0) * arrow_px)
    ay = int(np.clip(t["out_y"] / lim, -1.0, 1.0) * arrow_px)
    cv2.arrowedLine(out, (cx, cy), (cx + ax, cy + ay), magenta, 3, tipLength=0.25)

    # text panel
    scale = max(0.45, h / 1000.0)
    thick = 1 if scale < 0.8 else 2
    line_h = int(28 * scale) + 4
    lines = [
        f"phase {t['phase']} | alt {t['alt']:.2f} m",
        "base: FOUND" if t["found"] else "base: NOT FOUND",
        f"setpoint: ({cx},{cy}) px  err=0",
        (f"base: ({t['target_x']:.0f},{t['target_y']:.0f}) px"
         if t["found"] else "base: --"),
        f"err px: x={t['err_x_px']:+.1f} y={t['err_y_px']:+.1f}",
        f"err m : x={t['err_x_m']:+.3f} y={t['err_y_m']:+.3f}",
        f"pid out: x={t['out_x']:+.3f} y={t['out_y']:+.3f} z={t['out_z']:+.2f}",
    ]
    pad = 6
    panel_w = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
                  for s in lines) + 2 * pad
    panel_h = line_h * len(lines) + pad
    panel_w = min(panel_w, w)
    panel_h = min(panel_h, h)
    roi = out[0:panel_h, 0:panel_w]
    out[0:panel_h, 0:panel_w] = cv2.addWeighted(roi, 0.4, np.zeros_like(roi), 0.6, 0)
    for i, s in enumerate(lines):
        cv2.putText(out, s, (pad, line_h * (i + 1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, white, thick, cv2.LINE_AA)

    # legend (bottom-left)
    for i, (name, col) in enumerate([("setpoint", yellow), ("error", red), ("pid out", magenta)]):
        y = h - 10 - i * line_h
        cv2.rectangle(out, (pad, y - int(14 * scale)), (pad + 14, y), col, -1)
        cv2.putText(out, name, (pad + 22, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, white, thick, cv2.LINE_AA)
    return out

class CenterOnDetection(State):
    def __init__(self, blackboard: Blackboard) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

        cfg: Config = blackboard["config"]

        controler_p_xy = cfg.controler_p_xy
        controler_i_xy = cfg.controler_i_xy
        controler_d_xy = cfg.controler_d_xy
        controler_output_limits_xy = cfg.controler_output_limits_xy
        controler_integral_limits = cfg.controler_integral_limits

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

        self._saver: FrameSaver | None = None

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
            self.pid_x.reset()
            self.pid_y.reset()

            handler.open()
            if cfg.save_debug_frames:
                self._saver = FrameSaver(cfg.saved_frames_dir)
                self._saver.start()
            warmup = cfg.detect_warmup_frames
            for i in range(warmup): #Takes the warmup frames
                frame = handler.take_photo()
                yasmin.YASMIN_LOG_INFO(
                    f"Center warmup {i + 1}/{warmup}"
                    + (" (no frame)" if frame is None else "")
                )

            if not self._phase1(blackboard, drone, detector, handler, cfg):
                return ABORT

            self.pid_x.reset()
            self.pid_y.reset()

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
            if self._saver is not None:
                self._saver.stop()
                self._saver = None
            try:
                handler.close()
            except Exception:
                pass

    def _pick(self, drone: MavlinkDrone, detector: Detector, handler: ImageHandler,
          cfg: Config, result: DetectionResult) -> Tuple: #Returns a tuple of x and y of the closest detection
        center_dist = float("inf") #Infinite number to be replaced

        closer_x = cfg.image_center_x
        closer_y = cfg.image_center_y

        for base in result.filter_by_class("base"):
            dist = math.hypot(abs(base.center[0]-cfg.image_center_x), abs(base.center[1]-cfg.image_center_y))
            #Distance to the center of the image
            if (dist < center_dist):
                center_dist = dist
                closer_x = base.center[0]
                closer_y = base.center[1]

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

            h, w = cfg.camera_height, cfg.camera_width
            target_x, target_y = self._pick(drone, detector, handler, cfg, result)

            erro_x_pixel = target_x - w/2
            erro_y_pixel = target_y - h/2

            erro_x = erro_x_pixel / ppm(alt, cfg.camera_fov_h, cfg.camera_width) + cfg.image_offset_x
            erro_y = erro_y_pixel / ppm(alt, cfg.camera_fov_v, cfg.camera_height)

            output_x = self.pid_x.update(erro_x)
            output_y = self.pid_y.update(erro_y)
            output_z = 0.0

            self._save_detection(frame, result, detector, {
                "phase": 1, "alt": alt,
                "target_x": target_x, "target_y": target_y,
                "err_x_px": erro_x_pixel, "err_y_px": erro_y_pixel,
                "err_x_m": erro_x, "err_y_m": erro_y,
                "out_x": output_x, "out_y": output_y, "out_z": output_z,
            })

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

            if (abs(erro_x) <= cfg.center_threshold and abs(erro_y) <= cfg.center_threshold):
                    yasmin.YASMIN_LOG_INFO("Phase 1 successfull, changing into phase 2...")
                    return True

        drone.move_velocity(0.0, 0.0, 0.0, 0.0)
        yasmin.YASMIN_LOG_ERROR("TIMEOUT for phase 1...")
        return False

    def _phase2(self, blackboard: Blackboard, drone: MavlinkDrone, detector: Detector,
                handler: ImageHandler, cfg: Config) -> bool:
        yasmin.YASMIN_LOG_INFO(
            f"Center Phase 2"
            f"Threshold: {cfg.center_threshold} ->"
        )

        start = time.time()

        while time.time() - start < cfg.precision_landing_timeout:
            alt = drone.get_altitude()
            frame = handler.take_photo()
            result = detector.detect(frame)

            h, w = cfg.camera_height, cfg.camera_width
            target_x, target_y = self._pick(drone, detector, handler, cfg, result)

            erro_x_pixel = target_x - w/2
            erro_y_pixel = target_y - h/2

            erro_x = erro_x_pixel / ppm(alt, cfg.camera_fov_h, cfg.camera_width) + cfg.image_offset_x
            erro_y = erro_y_pixel / ppm(alt, cfg.camera_fov_v, cfg.camera_height)
            erro_z = drone.get_altitude() - cfg.landing_altitude

            output_x = self.pid_x.update(erro_x)
            output_y = self.pid_y.update(erro_y)
            if (alt > cfg.center_alt):
                output_z = -0.5 if (abs(erro_x)<=cfg.center_threshold and abs(erro_y)<=cfg.center_threshold and erro_z >= 0) else 0.0
            else:
                output_z = -0.5 if (abs(erro_x)<=cfg.center_threshold and abs(erro_y)<=cfg.center_threshold and erro_z>=0) else 0.0

            self._save_detection(frame, result, detector, {
                "phase": 2, "alt": alt,
                "target_x": target_x, "target_y": target_y,
                "err_x_px": erro_x_pixel, "err_y_px": erro_y_pixel,
                "err_x_m": erro_x, "err_y_m": erro_y,
                "out_x": output_x, "out_y": output_y, "out_z": output_z,
            })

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

        drone.move_velocity(0.0, 0.0, 0.0, 0.0)
        return False

    def _save_detection(self, frame: np.ndarray, result: DetectionResult,
                        detector: Detector, telemetry: dict) -> None:
        if self._saver is None or not self._saver.due():
            return
        self._saver.save("base_raw", "raw", frame)
        telemetry["found"] = len(list(result.filter_by_class("base"))) > 0
        annotated = draw_telemetry_overlay(
            detector.draw_detections(frame, result), telemetry)
        self._saver.save("base_annotated", "annotated", annotated)


class LandAndWait(State):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, ABORT])

    def _save_position(self, bases: list[VisitedBase]) -> list[dict[str, float]]:
        waypoints = []
        for base in bases:
            waypoints.append({
                "x": base["x"],
                "y": base["y"],
                "z": base["z"]
            })

        return waypoints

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
            drone.delay(6.0)

            drone_x = drone.position.position.x
            drone_y = drone.position.position.y
            drone_z = drone.get_altitude(source=AltitudeSource.LIDAR)
            yaw = drone.position.yaw
            drone_pose = (drone_x, drone_y)

            x, y = pixel_to_takeoff_frame(drone_z, drone_pose, yaw, cfg)

            landing: VisitedBase = {
                "x": x,
                "y": y,
                "z": drone.get_altitude(),
                "timestamp": time.time()
            }
            visited = blackboard["visited_bases"]
            visited.append(landing)

            blackboard["visited_bases"] = visited
            blackboard["base_positions"] = self._save_position(visited)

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