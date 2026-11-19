import time
from pathlib import Path
import yasmin
import numpy as np
import timm
import torch
from ultralytics import YOLO
import cv2
from arm_gesture_detector import ArmGestureDetector

from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from pathlib import Path



from nectar.control import (
    MavrosDrone,
)

from config import Config
from image_saver import ImageSaver, draw_overlay, draw_pose_overlay



class HumanGuided(State):

    def __init__(self, config: Config):
        self.config = config

        super().__init__(
            outcomes=[
                SUCCEED,
                ABORT
            ]
        )
        _ROOT = Path(__file__).resolve().parents[2]   # pasta Humano-Enxame/

        detector_path: str = str(_ROOT / 'models/hand_detector/best.pt')
        classifier_path: str = str(_ROOT / 'models/gesture_classifier/best.pt')
                
        self.return_start = None
        self.command_times = 0
        self.command = ""
        self.last_command = ""
        if not self.config.pose_mode:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            self._hand_detector = YOLO(detector_path)

            checkpoint = torch.load(
                str(classifier_path), map_location="cpu", weights_only=True
            )
            self.classes = checkpoint["classes"]
            self.crop_size = checkpoint["tamanho"]
            self.padding = checkpoint["padding"]
            self.mean = np.array(checkpoint["media"], dtype=np.float32)
            self.std = np.array(checkpoint["desvio"], dtype=np.float32)

            self._gesture_classifier = timm.create_model(
                checkpoint["modelo"],
                pretrained=False,
                num_classes=len(self.classes),
            )
            self._gesture_classifier.load_state_dict(checkpoint["state_dict"])
            self._gesture_classifier.to(self.device).eval()                     #67
        else:
            self._arm_detector = ArmGestureDetector(str(_ROOT / "models/pose/yolo11n-pose.pt"))
        

        # Salvamento de imagens (somente observação, não afeta a lógica)
        self._saver = None
        self._last_boxes = []
        self._last_labels = None
        self._last_confs = None
        self._last_gestures = None


    def execute(self, blackboard: Blackboard):
        
        cfg : Config = blackboard['config']

        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR(
                "Drone not available..."
            )
            return ABORT

        drone: MavrosDrone = blackboard["drone"]

        if "camera" not in blackboard:
            yasmin.YASMIN_LOG_ERROR(
                "Camera not available"
            )
            return ABORT

        camera = blackboard["camera"]

        if cfg.save_images and self._saver is None:
            try:
                self._saver = ImageSaver(cfg.save_images_dir, every_n=cfg.save_images_every_n)
            except Exception as e:
                yasmin.YASMIN_LOG_WARN(f"Não foi possível iniciar o salvamento de imagens: {e}")

        

        try:

            while True:

                frame = camera.take_photo()

                if frame is None:
                    drone.move_velocity(0.0, 0.0, 0.0)
                    self.command = "Nothing"
                    self.return_start = None
                    self._update_treshold()
                    continue

                
                
                self.command = self._choose_command(frame, cfg)
                self._update_treshold()

                if self._saver is not None:
                    self._save_images(frame)



                self.return_start = None
                
                yasmin.YASMIN_LOG_INFO(f"Command detected: {self.command}" if self.command != "Nothing" else  f"Nothing...")
                
                match self.command:
                    
                    case "Return":
                        if self.command_times >= cfg.return_treshold:
                            input("confirm return... press enter")
                            yasmin.YASMIN_LOG_INFO("Return detected... SUCEEDING")
                            return SUCCEED                    
                    case "Land":  # Landed gesture
                        
                        if self.command_times >= cfg.land_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mLanding!\033[0m")
                            drone.land()
                            drone.takeoff(1.7, max_retries=10, timeout=9.67, precision=0.2) #67
                            if "home_takeoff" in blackboard:
                                drone.set_takeoff_position(blackboard["home_takeoff"])
                                yasmin.YASMIN_LOG_INFO("Restored home takeoff origin after re-takeoff")
                            drone.delay(2)
                            self.command_times = 0       

        
                    case "Up":  # 
                        if self.command_times >= cfg.up_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mGoing Up!\033[0m")
                            drone.move_velocity(0, 0, cfg.up_velocity)
                            self.last_command = self.command
                    case "Down":  # Down
                        if self.command_times >= cfg.down_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mGoing Down!\033[0m")
                            drone.move_velocity(0, 0, cfg.down_velocity)
                            self.last_command = self.command                        
                    case "Foreward":  # Foreward
                        if self.command_times >= cfg.foreward_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mMoving Foward!\033[0m")
                            drone.move_velocity(cfg.foreward_velocity, 0, 0)
                            self.last_command = self.command                        

                    case "Backward":  # Backward
                        if self.command_times >= cfg.backward_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mMoving Backwards!\033[0m")
                            drone.move_velocity(cfg.backward_velocity, 0, 0)
                            self.last_command = self.command                        

                    case "Left":  # Left
                        if self.command_times >= cfg.left_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mMoving to Left!\033[0m")
                            drone.move_velocity(0, -cfg.lateral_velocity, 0)
                            self.last_command = self.command                        
                    case "Right":  # Right
                        if self.command_times >= cfg.right_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mMoving to Right!\033[0m")
                            drone.move_velocity(0, cfg.lateral_velocity, 0)
                            self.last_command = self.command                        

                    case "Yawl_left": # yawl left
                        if self.command_times >= cfg.yawl_left_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mYawing left!\033[0m")
                            drone.move_velocity(vyaw=cfg.yaw_velocity)
                            self.last_command = self.command                        

                    case "Yawl_right": # yawl right
                        if self.command_times >= cfg.yawl_right_treshold:
                            yasmin.YASMIN_LOG_INFO(f"\033[92mYawing Right!\033[0m")
                            drone.move_velocity(vyaw=-cfg.yaw_velocity)
                            self.last_command = self.command

                    case "Nothing":
                        drone.move_velocity(0, 0, 0) #fica parado caso perca detecção
                        continue
                      
        except Exception as e:
            yasmin.YASMIN_LOG_INFO(f"ERROR DUE TO: {e}")
            return ABORT

    def _detection_unpacking(self, frame, cfg : Config):
        """
        Recebe uma imagem em BGR e retorna uma tupla de (mão_direita, mão_esquerda)
        para usar no command
        """
    
        
        det = self._hand_detector(
            frame, conf=cfg.min_det_conf, verbose=False
        )[0]

        # registro para o overlay salvo (não altera o fluxo)
        self._last_boxes = [] if det.boxes is None else det.boxes.xyxy.cpu().numpy().astype(int).tolist()
        self._last_labels = None
        self._last_confs = None
        self._last_gestures = None

        if det.boxes is None or len(det.boxes) < 2:
            return None

        confs = det.boxes.conf.cpu().numpy()
        top2 = np.argsort(-confs)[:2]
        boxes = det.boxes.xyxy.cpu().numpy()[top2].astype(int)


        boxes = sorted(boxes, key=lambda b: (b[0] + b[2]) / 2)
        self._last_boxes = [list(b) for b in boxes]

        crops = []
        h, w = frame.shape[:2]
        for box in boxes:
            x1, y1, x2, y2 = box
            pad_x = int((x2 - x1) * self.padding)
            pad_y = int((y2 - y1) * self.padding)
            x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return None

            crop = cv2.resize(
                crop,
                (self.crop_size, self.crop_size),
                interpolation=cv2.INTER_LINEAR,
            )
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
            crop /= 255.0
            crop = (crop - self.mean) / self.std
            crops.append(torch.from_numpy(crop.transpose(2, 0, 1)))

        batch = torch.stack(crops).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self._gesture_classifier(batch), dim=1)
        confidences, indices = probabilities.max(dim=1)
        labels = [
            self.classes[index] if confidence >= cfg.min_cls_conf else None
            for index, confidence in zip(indices.tolist(), confidences.tolist())
        ]

        self._last_labels = labels
        self._last_confs = confidences.tolist()
        self._last_gestures = (labels[0], labels[1])

        right_label, left_label = labels
        return (right_label, left_label)
    
    def _choose_command(self, frame, cfg : Config):
        if not cfg.pose_mode:
        
            resultado = self._detection_unpacking(frame, cfg)
            
            yasmin.YASMIN_LOG_INFO(f"resultado: {resultado}")
            
            match resultado:
                case ("l", "l"):  # Landed gesture
                    return "Land"
                        
                case ("indicador", "indicador"):  # Up
                    return "Up"
                case ("fechada", "fechada"):  # Down
                    return "Down"
                
                case ("l", "fechada"):  # Foreward
                    return "Foreward"
                case ("l", "aberta"):  # Backward
                    return "Backward"
                case ("fechada", "aberta"):  # Left
                    return "Left"
                case ("aberta", "fechada"):  # Right
                    return "Right"
                
                case ("indicador", "fechada"): # yawl left
                    return "Yawl_left"
                case ("fechada", "indicador"): # yawl right
                    return "Yawl_right"
                case ("indicador", "l"):
                    return  "Return"
                case _:
                    return "Nothing" 
        else:  
            
            command = self._arm_detector.detect(frame, cfg.min_det_conf)

            # mantém o overlay salvo funcionando
            self._last_boxes = self._arm_detector._last_boxes
            self._last_labels = self._arm_detector._last_states
            self._last_confs = None
            self._last_gestures = self._arm_detector._last_states

            yasmin.YASMIN_LOG_INFO(f"resultado: {command}")
            return command
            
    def _save_images(self, frame):
        try:
            if self.config.pose_mode:
                det = self._arm_detector
                overlay = draw_pose_overlay(
                    frame,
                    det._last_boxes,
                    det._last_kpts,
                    det._last_kconf,
                    det._last_states,
                    det._last_raw_gesture,
                    self.command,
                    self.command_times,
                    min_kpt_conf=det.pose_cfg.min_kpt_conf,
                )
            else:
                overlay = draw_overlay(
                    frame,
                    self._last_boxes,
                    self._last_labels,
                    self._last_confs,
                    self._last_gestures,
                    self.command,
                    self.command_times,
                )
            self._saver.submit(frame, overlay)
        except Exception as e:
            yasmin.YASMIN_LOG_WARN(f"Falha ao salvar imagem: {e}")

    def _update_treshold(self):
        if self.command in ("Nothing"):
            self.command_times = 0
        elif self.command != self.last_command:
            self.command_times = 1
        else:
            self.command_times += 1

        self.last_command = self.command
