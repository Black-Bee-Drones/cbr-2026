import yasmin

from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT

from ..tello import DroneTello
from ..hand_gesture_detector import (
    HandGestureDetector,
    HandGesture
)


class HumanGuided(State):

    def __init__(self):

        super().__init__(
            outcomes=[
                SUCCEED,
                ABORT
            ]
        )

        self.hand_detector = HandGestureDetector(
            "models/hand_landmarker.task" #NOTE prestar atenção no caminho de diretório do modelo
        )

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

                gestures = self.hand_detector.detect(frame)

                left_hand = gestures["left"]
                right_hand = gestures["right"]

                yasmin.YASMIN_LOG_INFO(
                    f"LEFT: {left_hand.name} | "
                    f"RIGHT: {right_hand.name}"
                )

                gesture = self._choose_gesture(
                    left_hand,
                    right_hand
                )

                self._execute_gesture(
                    tello,
                    gesture
                )

        except Exception as e:

            yasmin.YASMIN_LOG_ERROR(
                f"ERRO: {e}"
            )

            return ABORT

    def _choose_gesture(
        self,
        left_hand: HandGesture,
        right_hand: HandGesture
    ):

        left_active = (
            left_hand != HandGesture.NONE
        )

        right_active = (
            right_hand != HandGesture.NONE
        )

        # -----------------------------------------
        # Nenhuma mão fazendo comando
        # -----------------------------------------

        if not left_active and not right_active:
            return HandGesture.NONE

        # -----------------------------------------
        # Somente mão esquerda
        # -----------------------------------------

        if left_active and not right_active:
            return left_hand

        # -----------------------------------------
        # Somente mão direita
        # -----------------------------------------

        if right_active and not left_active:
            return right_hand

        # -----------------------------------------
        # Duas mãos fazendo o mesmo gesto
        # -----------------------------------------

        if left_hand == right_hand:
            return left_hand

        # -----------------------------------------
        # Duas mãos fazendo comandos diferentes
        # -----------------------------------------

        yasmin.YASMIN_LOG_WARN(
            "Two different gestures detected. "
            "Ignoring command."
        )

        return HandGesture.NONE

    def _execute_gesture(
        self,
        tello: DroneTello,
        gesture: HandGesture
    ):

        if gesture == HandGesture.NONE:
            return

        if gesture == HandGesture.LEFT:

            yasmin.YASMIN_LOG_INFO(
                "GESTURE -> LEFT"
            )

            tello.move_left(20)

        elif gesture == HandGesture.RIGHT:

            yasmin.YASMIN_LOG_INFO(
                "GESTURE -> RIGHT"
            )

            tello.move_right(20)

        elif gesture == HandGesture.UP:

            yasmin.YASMIN_LOG_INFO(
                "GESTURE -> UP"
            )

            tello.move_up(20)

        elif gesture == HandGesture.DOWN:

            yasmin.YASMIN_LOG_INFO(
                "GESTURE -> DOWN"
            )

            tello.move_down(20)

        elif gesture == HandGesture.FORWARD:

            yasmin.YASMIN_LOG_INFO(
                "GESTURE -> FORWARD"
            )

            tello.move_forward(20)

        elif gesture == HandGesture.BACKWARD:

            yasmin.YASMIN_LOG_INFO(
                "GESTURE -> BACKWARD"
            )

            tello.move_back(20)