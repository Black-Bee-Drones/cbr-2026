import yasmin

from ..detector import HumanDetector
from nectar.control import MavrosDrone
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT

from ..constants import (
    LIMIT_X_LEFT,
    LIMIT_X_RIGHT,
    LIMIT_Y_UP,
    LIMIT_Y_DOWN,
    FOREWARD_FAST_TRESHOLD,
    FOREWARD_STOP_TRESHOLD,
    BLANK_MAXIMUN,
    FOREWARD_FAST_VELOCITY,
    FOREWARD_SLOW_VELOCITY
)

#NOTE IMPLEMENTAR MODELO DE DECISÃO BASEADO EM TAMANHO DE H DA DETECÇÃO


class Goto_human(State):

    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.human_detector = HumanDetector()
        self.blank_frames = 0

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
            
        camera = blackboard["camera"]

        try:

            while True:

                frame = camera.take_photo()

                results = self.human_detector.detect(
                    frame,
                    classes=[0]
                )

                if not results:

                    if self.blank_frames > BLANK_MAXIMUN:
                        drone.move_velocity(0.30, 0, 0)
                        self.blank_frames = 0
                    
                    yasmin.YASMIN_LOG_INFO("HUMAN LOST...") #NOTE criar uma função de hoover para o drone enontrar o humano
                    drone.move_velocity(0.05, 0, 0) #TENTATIVA  DE FAZER O DRONE ENXERGAR O PILOTO
                    
                    self.blank_frames += 1
                    continue

                self.blank_frames = 0
                yasmin.YASMIN_LOG_INFO("HUMAN FOUND...")
                outcome = self.movement_decision(
                    drone=drone,
                    results=results
                ) #NOTE TALVEZ FAZER UM PID MELHOR AQUI

                if outcome == SUCCEED:
                    return SUCCEED

        except Exception as e:

            yasmin.YASMIN_LOG_ERROR(
                f"ERRO DUE TO: {e}"
            )

            return ABORT

    def movement_decision(self, drone: MavrosDrone, results):
        
        """
        FUNÇÃO ABSTRAI DECISAO DE MOVIMENTO DO DRONE ATÉ CHEGAR PERTO
        DEMAIS PARA PODER AVANÇAR
        """
        
        for result in results:
            
            for box in result.boxes:
                
                x, y, w, h = box.xywh[0]
                
                cx = x
                cy = y           

                if  LIMIT_X_LEFT <= cx <= LIMIT_X_RIGHT:
                    yasmin.YASMIN_LOG_INFO("Drone alinhado em X")
                
                elif  cx < LIMIT_X_LEFT:
                    drone.move_velocity(0, -0.40, 0) #velociade para o drone ir a direita
                    return
                elif  cx > LIMIT_X_RIGHT:
                    drone.move_velocity(0, 0.40, 0) #velociade para o drone ir a esquerda
                    return

                if  LIMIT_Y_DOWN <= cy <= LIMIT_Y_UP:
                    yasmin.YASMIN_LOG_INFO("Drone alinhado em Y")
                elif cy < LIMIT_Y_DOWN:
                    drone.move_velocity(0, 0, 0.20) #velociade para o drone ir para cima
                    return
                elif cy > LIMIT_Y_UP:
                    drone.move_velocity(0, 0, -0.20) #velociade para o drone ir para baixo
                    return

                if h < FOREWARD_FAST_TRESHOLD:
                    drone.move_velocity(FOREWARD_FAST_VELOCITY, 0, 0) #velociade para o drone ir para frente rápido
                    return
                elif h < FOREWARD_STOP_TRESHOLD:
                    drone.move_velocity(FOREWARD_SLOW_VELOCITY, 0, 0) #velociade para o drone ir para frente lento
                    return
                
                else:
                    yasmin.YASMIN_LOG_INFO("Drone chegou ao humano MUDANDO PARA HUMAN GUIDED")
                    return SUCCEED
        return