import math
import time
import cv2
import numpy as np
from traceback import format_exc
from typing import Optional, Tuple

import yasmin
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED, CANCEL

from nectar.ai import Detector, DetectionResult
from nectar.control import MoveReference, VehicleDrone
from nectar.control.pid import PIDController
from nectar.vision.camera.handler import ImageHandler

from pkg_delivery.config import Config

class DetectPackage(State):
    """
    Yasmin state para centralização translacional (X, Y) e rotacional (Yaw) 
    sobre o pacote de primeiros socorros utilizando YOLO OBB.
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL, ABORT])

    def execute(self, blackboard: Blackboard) -> str:
        required = ("drone", "target_package", "mapped_packages", "config", "camera")
        if not all(k in blackboard and blackboard[k] is not None for k in required):
            yasmin.YASMIN_LOG_ERROR("DetectPackage: Recursos faltando no blackboard.")
            return ABORT

        blackboard.set("active_detector", "pkg")
        
        drone: VehicleDrone = blackboard["drone"]
        camera: ImageHandler = blackboard["camera"]
        detector: Detector = blackboard["pkg_detector"]
        cfg: Config = blackboard["config"]

        current_package_idx = blackboard["target_package"]
        mapped_packages = blackboard["mapped_packages"]
        target = mapped_packages[current_package_idx]
        
        if target.get("status") != "pendente":
            yasmin.YASMIN_LOG_ERROR(f"Alvo {current_package_idx} não está pendente. Abortando centralização.")
            return CANCEL

        target_x_world, target_y_world = target["coords"]

        # Instanciação dos PIDs nativos do Nectar SDK
        pid_x = PIDController(
            kp=cfg.controller_pkg_p_xy,
            ki=cfg.controller_pkg_i_xy,
            kd=cfg.controller_pkg_d_xy,
            output_limits=cfg.pkg_output_limits,
            setpoint=0.0
        )
        
        pid_y = PIDController(
            kp=cfg.controller_pkg_p_xy,
            ki=cfg.controller_pkg_i_xy,
            kd=cfg.controller_pkg_d_xy,
            output_limits=cfg.pkg_output_limits,
            setpoint=0.0
        )

        pid_yaw = PIDController(
            kp=cfg.controller_pkg_yaw_kp,
            ki=cfg.controller_pkg_i_xy,
            kd=cfg.controller_pkg_d_xy,
            output_limits=(-0.2, 0.2), # Limite de rad/s
            setpoint=0.0
        )

        start_time = time.time()
        aligned_frames_count = 0

        yasmin.YASMIN_LOG_INFO("Iniciando centralização e aquisição visual do pacote...")

        try:
            camera.open()
            # Descarta warmup frames
            for _ in range(cfg.pkg_detect_warmup_frames):
                camera.take_photo()

            while True:
                # 1. Verificação de Timeout do Estado
                if time.time() - start_time >= cfg.pkg_centering_timeout:
                    yasmin.YASMIN_LOG_ERROR("Timeout em DetectPackage.")
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                    return ABORT

                vision_data = camera.take_photo()
                result = vision_data.get("pkg_result") if isinstance(vision_data, dict) else None

                # 3. Geofencing
                local_pose = drone.local_pose
                if local_pose is None:
                    yasmin.YASMIN_LOG_ERROR("DetectPackage: Pose local do drone indisponível.")
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                    aligned_frames_count = 0
                    continue

                dist_to_target = math.hypot(
                    local_pose.position.x - target_x_world,
                    local_pose.position.y - target_y_world
                )
                
                if dist_to_target > cfg.ghost_rejection_radius_m:
                    yasmin.YASMIN_LOG_INFO("Interrompendo movimento - DRONE MUITO AFASTADO do pacote atual")
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                    aligned_frames_count = 0
                    continue

                # Lida com ausência de detecções ou ausência de OBB no frame
                if result is None or not hasattr(result, 'obb') or result.obb is None:
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                    aligned_frames_count = 0
                    continue

                bases = []
                packages = []
                
                classes = result.obb.cls.cpu().numpy().astype(int)
                xywhr_list = result.obb.xywhr.cpu().numpy()
                xyxyxyxy_list = result.obb.xyxyxyxy.cpu().numpy()

                for cls_id, xywhr, xyxyxyxy in zip(classes, xywhr_list, xyxyxyxy_list):
                    class_name = result.names[cls_id]
                    
                    obj_data = {
                        "center": (float(xywhr[0]), float(xywhr[1])),
                        "angle_rad": float(xywhr[4]),
                        "polygon": xyxyxyxy 
                    }
                    
                    if class_name in ["delivery_base", "base"]:
                        bases.append(obj_data)
                    elif class_name == "package":
                        packages.append(obj_data)

                valid_package = None
                
                for pkg in packages:
                    pkg_center = pkg["center"]
                    for base in bases:
                        # validar se o ponto (centro do pacote) está contido dentro do polígono girado (xyxyxyxy) da base OBB
                        if cv2.pointPolygonTest(base["polygon"], pkg_center, measureDist=False) >= 0:
                            valid_package = pkg
                            break
                    if valid_package:
                        break
                
                if not valid_package:
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                    aligned_frames_count = 0
                    continue

                err_x_px = valid_package["center"][0] - cfg.camera_down_image_center_x
                err_y_px = valid_package["center"][1] - cfg.camera_down_image_center_y
                
                # YOLO OBB returns an angle (radians) in range [-pi/4, 3pi/4)
                err_yaw_rad = valid_package["angle_rad"]
                err_yaw_deg = math.degrees(err_yaw_rad)

                cmd_x_cam = pid_x.update(err_x_px)
                cmd_y_cam = pid_y.update(err_y_px)
                cmd_yaw_rad = pid_yaw.update(err_yaw_rad) 

                drone_vx = -cmd_y_cam 
                drone_vy = -cmd_x_cam 

                yasmin.YASMIN_LOG_INFO(
                    f"Erro Px: X={err_x_px:.1f}, Y={err_y_px:.1f} | Yaw: {err_yaw_deg:.1f}° ({err_yaw_rad:.2f} rad) | "
                    f"Vel Body: vx={drone_vx:.2f}, vy={drone_vy:.2f}, vyaw={cmd_yaw_rad:.2f}"
                )

                drone.move_velocity(
                    vx=drone_vx,
                    vy=drone_vy,
                    vz=0.0,
                    vyaw=cmd_yaw_rad, 
                    reference=MoveReference.BODY
                )

                if (abs(err_x_px) <= cfg.pkg_center_threshold_px and 
                    abs(err_y_px) <= cfg.pkg_center_threshold_px and
                    abs(err_yaw_deg) <= cfg.pkg_center_yaw_tolerance_deg):
                    
                    aligned_frames_count += 1
                    if aligned_frames_count >= cfg.pkg_center_required_frames:
                        yasmin.YASMIN_LOG_INFO("DETECÇÃO e CENTRALIZAÇÃO FINALIZADA! Iniciando Precision Catch.")
                        drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                        return SUCCEED
                else:
                    aligned_frames_count = 0

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Erro crítico no DetectPackage: {format_exc()}")
            return ABORT
        finally:
            try:
                drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
            except Exception:
                pass