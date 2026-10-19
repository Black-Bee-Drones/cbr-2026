import yasmin

from ..detector import HumanDetector
from ..tello import DroneTello
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT

from ..constants import (
    LIMIT_X_LEFT,
    LIMIT_X_RIGHT,
    LIMIT_Y_UP,
    LIMIT_Y_DOWN,
    FOREWARD_FAST_TRESHOLD,
    FOREWARD_STOP_TRESHOLD,
    BLANK_MAXIMUN
)

#NOTE IMPLEMENTAR MODELO DE DECISÃO BASEADO EM TAMANHO DE H DA DETECÇÃO


class Goto_human(State):

    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.human_detector = HumanDetector()
        self.blank_frames = 20

    def execute(self, blackboard: Blackboard):

        if "tello" not in blackboard:
            yasmin.YASMIN_LOG_ERROR(
                "Tello not available..."
            )
            return ABORT

        tello: DroneTello = blackboard["tello"]

        try:

            while True:

                frame = tello.get_frame()

                results = self.human_detector.detect(
                    frame,
                    classes=[0]
                )

                if not results:

                    if self.blank_frames > BLANK_MAXIMUN:
                        tello.move_forward(10)
                        self.blank_frames = 0
                    
                    self.blank_frames += 1
                    continue

                self.blank_frames = 0
                outcome = self.movement_decision(
                    tello=tello,
                    results=results
                )

                if outcome == SUCCEED:
                    return SUCCEED

        except Exception as e:

            yasmin.YASMIN_LOG_ERROR(
                f"ERROR DUE TO: {e}"
            )

            return ABORT

    def movement_decision(self, tello: DroneTello, results):
        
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
                    yasmin.YASMIN_LOG_INFO("Tello alinhado em X")
                
                elif  cx < LIMIT_X_LEFT:
                    tello.move_right(15)
                    return
                elif  cx > LIMIT_X_RIGHT:
                    tello.move_left(17)
                    return

                if  LIMIT_Y_DOWN <= cy <= LIMIT_Y_UP:
                    yasmin.YASMIN_LOG_INFO("Tello alinhado em Y")
                elif cy < LIMIT_Y_DOWN:
                    tello.move_up(15)
                    return
                elif cy > LIMIT_Y_UP:
                    tello.move_down(17)
                    return

                if h < FOREWARD_FAST_TRESHOLD:
                    tello.move_forward(20)
                    return
                elif h < FOREWARD_STOP_TRESHOLD:
                    tello.move_forward(10)
                    return
                
                else:
                    yasmin.YASMIN_LOG_INFO("Tello chegou ao humano MUDANDO PARA HUMAN GUIDED")
                    return SUCCEED
        return