import time
import yasmin
import numpy as np
from ultralytics import YOLO
import cv2

from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT


from nectar.control import (
    MavrosDrone,
)


from ..constants import (
    CROP_SIZE,
    MIN_DET_CONF,
    MIN_CLS_CONF,
    SECONDS_HOLD_GESTURE,
    LAND_TRESHOLD,
    UP_TRESHOLD,
    DOWN_TRESHOLD,
    FOREWARD_TRESHOLD,
    BACKWARD_TRESHOLD,
    LEFT_TRESHOLD,
    RIGHT_TRESHOLD,
    YAWL_LEFT_TRESHOLD,
    YAWL_RIGHT_TRESHOLD
)


class HumanGuided(State):

    def __init__(self):

        super().__init__(
            outcomes=[
                SUCCEED,
                ABORT
            ]
        )

        self.return_start = None
        self.command_times = 0
        self.command = ""
        self.last_command = ""
        self._hand_detector = YOLO("models/hand_detector/best.pt")
        self._gesture_classifier = YOLO("models/gesture_classifier/best.pt")




    def execute(self, blackboard: Blackboard):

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


        try:

            while True:

                frame = camera.take_photo()

                if frame is None:
                    drone.move_velocity(0.0, 0.0, 0.0)
                    self.command = "Nothing"
                    self.return_start = None
                    self._update_treshold()
                    continue

                
                
                self.command = self._choose_command(frame)
                self._update_treshold()


                if self.command == "Return":
                    drone.move_velocity(0, 0, 0) # ele vai ficar parado esperandoos 2s p confirmar o gesto

                    if self.return_start is None:
                        self.return_start = time.monotonic()
                        yasmin.YASMIN_LOG_INFO("RETURN gesture detected")

                    elif time.monotonic() - self.return_start >= SECONDS_HOLD_GESTURE:
                        yasmin.YASMIN_LOG_INFO('RETURN confirmed')
                        return SUCCEED

                    continue

                self.return_start = None
                
                yasmin.YASMIN_LOG_INFO(f"Command detected: {self.command}" if self.command != "Nothing" else  f"Nothing...")
                
                match self.command:
                    
                    
                    case "Land":  # Landed gesture
                        
                        if self.command_times >= LAND_TRESHOLD:
                            drone.land()
                            drone.takeoff(1.7, max_retries=10, timeout=30.0, precision=0.2)
                            drone.delay(2)
                            self.last_command = self.command
                            

        
                    case "Up":  # 
                        if self.command_times >= UP_TRESHOLD:
                            drone.move_velocity(0, 0, 0.10)
                            self.last_command = self.command
                    case "Down":  # Down
                        if self.command_times >= DOWN_TRESHOLD:
                            drone.move_velocity(0, 0, -0.10)
                            self.last_command = self.command                        
                    case "Foreward":  # Foreward
                        if self.command_times >= FOREWARD_TRESHOLD:
                            drone.move_velocity(0.30, 0, 0)
                            self.last_command = self.command                        

                    case "Backward":  # Backward
                        if self.command_times >= BACKWARD_TRESHOLD:
                            drone.move_velocity(-0.30, 0, 0)
                            self.last_command = self.command                        

                    case "Left":  # Left
                        if self.command_times >= LEFT_TRESHOLD:
                            drone.move_velocity(0, 0.20, 0)
                            self.last_command = self.command                        
                    case "Right":  # Right
                        if self.command_times >= RIGHT_TRESHOLD:
                            drone.move_velocity(0, -0.20, 0)
                            self.last_command = self.command                        

                    case "Yawl_left": # yawl left
                        if self.command_times >= YAWL_LEFT_TRESHOLD:
                            drone.move_velocity(vyaw=0.25*3.14)
                            self.last_command = self.command                        

                    case "Yawl_right": # yawl right
                        if self.command_times >= YAWL_RIGHT_TRESHOLD:
                            drone.move_velocity(vyaw=-0.25*3.14)
                            self.last_command = self.command

                    case "Nothing":
                        drone.move_velocity(0, 0, 0) #fica parado caso perca detecção
                        continue
                      
        except Exception as e:
            yasmin.YASMIN_LOG_INFO(f"ERROR DUE TO: {e}")
            return ABORT

    def _detection_unpacking(self, frame):
        """
        Recebe uma imagem em BGR e retorna uma tupla de (mão_direita, mão_esquerda)
        para usar no command
        """
        det = self._hand_detector(
            frame, conf=MIN_DET_CONF, verbose=False
        )[0]

        if det.boxes is None or len(det.boxes) < 2:
            return None

        confs = det.boxes.conf.cpu().numpy()
        top2 = np.argsort(-confs)[:2]
        boxes = det.boxes.xyxy.cpu().numpy()[top2].astype(int)


        boxes = sorted(boxes, key=lambda b: (b[0] + b[2]) / 2)

        h, w = frame.shape[:2]
        size = CROP_SIZE
        crops = []
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return None

            crops.append(cv2.resize(crop, (size, size)))

        results = self._gesture_classifier(crops, verbose=False)

        labels = []
        for r in results:
            idx = r.probs.top1
            conf = float(r.probs.top1conf)
            labels.append(r.names[idx] if conf >= MIN_CLS_CONF else None)

        right_label, left_label = labels
        return (right_label, left_label)
    
    def _choose_command(self, frame):
        
        
        match self._detection_unpacking(frame):
            case ("ok", "ok"):  # Landed gesture
                return "Land"
                    
            case ("indicador", "indicador"):  # Up
                return "Up"
            case ("punho", "punho"):  # Down
                return "Down"
            
            case ("polegar_indicador", "polegar_indicador"):  # Foreward
                return "Foreward"
            case ("rock", "rock"):  # Backward
                return "Backward"
            case ("polegar", "aberta"):  # Left
                return "Left"
            case ("aberta", "polegar"):  # Right
                return "Right"
            
            case ("punho", "mindinho"): # yawl left
                return "Yawl_left"
            case ("mindinho", "punho"): # yawl right
                return "Yawl_right"
            case ("medio_anilar_minimo", "medio_anilar_minimo"): #Return
                return "Return"
            case _:
                return "Nothing" 
            
    def _update_treshold(self):
        if self.command in ("Nothing", "Return"):
            self.command_times = 0
        elif self.command != self.last_command:
            self.command_times = 1
        else:
            self.command_times += 1

        self.last_command = self.command
