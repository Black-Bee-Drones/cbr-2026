import math
import time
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
        required = ("drone", "target_package", "mapped_packages", "config", "pkg_detector", "camera")
        if not all(k in blackboard and blackboard[k] is not None for k in required):
            yasmin.YASMIN_LOG_ERROR("DetectPackage: Recursos faltando no blackboard.")
            return ABORT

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
            output_limits=(-0.4, 0.4), # Limite de rad/s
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
                if time.time() - start_time >= cfg.centering_timeout:
                    yasmin.YASMIN_LOG_ERROR("Timeout em DetectPackage.")
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                    return ABORT

                frame = camera.take_photo()
                result: DetectionResult = detector.detect(frame)

                # 3. Geofencing
                local_pose = drone.local_pose.translation
                dist_to_target = math.hypot(local_pose[0] - target_x_world, local_pose[1] - target_y_world)
                
                if dist_to_target > cfg.ghost_rejection_radius_m:
                    yasmin.YASMIN_LOG_INFO("Drone muito afastado da coordenada pendente mapeada. Interrompendo movimento...")
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                    aligned_frames_count = 0
                    continue

                bases = result.filter_by_class(["delivery_base"]).detections
                packages = result.filter_by_class(["package"]).detections
                valid_package = None
                
                for pkg in packages:
                    for base in bases:
                        # Checks if the package's OBB (pkg.center) is contained within the base's bounding box
                        if (base.xyxy[0] <= pkg.center[0] <= base.xyxy[2] and 
                            base.xyxy[1] <= pkg.center[1] <= base.xyxy[3]):
                            valid_package = pkg
                            break
                    if valid_package:
                        break
                
                if not valid_package:
                    drone.move_velocity(vx=0.0, vy=0.0, vz=0.0, vyaw=0.0, reference=MoveReference.BODY)
                    aligned_frames_count = 0
                    continue

                err_x_px = valid_package.center[0] - cfg.camera_down_image_center_x
                err_y_px = valid_package.center[1] - cfg.camera_down_image_center_y
                
                # Assumindo que o OBB injeta um atributo 'angle' ou utilizamos a largura/altura 
                # para calcular a rotação em relação à face de 19.5cm do kit
                err_yaw_deg = getattr(valid_package, 'angle', 0.0) 

                cmd_x_cam = pid_x.update(err_x_px)
                cmd_y_cam = pid_y.update(err_y_px)
                cmd_yaw_rad = pid_yaw.update(err_yaw_deg)

                drone_vx = -cmd_y_cam 
                drone_vy = -cmd_x_cam 

                yasmin.YASMIN_LOG_INFO(
                    f"Erro Px: X={err_x_px:.1f}, Y={err_y_px:.1f}, Yaw={err_yaw_deg:.1f}° | "
                    f"Vel Body: vx={drone_vx:.2f}, vy={drone_vy:.2f}, vyaw={cmd_yaw_rad:.2f}"
                )

                drone.move_velocity(
                    vx=drone_vx,
                    vy=drone_vy,
                    vz=0.0,
                    vyaw=cmd_yaw_rad, 
                    reference=MoveReference.BODY
                )

                if (abs(err_x_px) <= cfg.center_threshold_px and 
                    abs(err_y_px) <= cfg.center_threshold_px and
                    abs(err_yaw_deg) <= cfg.centralization_yaw_tolerance_deg):
                    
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