import time
from enum import Enum

import cv2
import mediapipe as mp
from .constants import (
    MIN_MOVEMENT,
    DOMINANCE_RATIO
)



class HandGesture(Enum):
    NONE = 0
    LEFT = 1
    RIGHT = 2
    UP = 3
    DOWN = 4
    FORWARD = 5
    BACKWARD = 6


class HandGestureDetector:

    def __init__(self, model_path: str):

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=RunningMode.VIDEO,

            # Permite detectar as duas mãos
            num_hands=2,

            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.landmarker = HandLandmarker.create_from_options(options)

        self.last_timestamp_ms = 0

    def detect(self, frame):
        """
        Recebe um frame BGR do OpenCV.

        Retorna um dicionário:

        {
            "left": HandGesture.RIGHT,
            "right": HandGesture.UP
        }

        As chaves "left" e "right" representam a mão
        ESQUERDA e DIREITA da pessoa.

        Caso nenhuma mão seja encontrada:

        {
            "left": HandGesture.NONE,
            "right": HandGesture.NONE
        }
        """

        gestures = {
            "left": HandGesture.NONE,
            "right": HandGesture.NONE
        }

        if frame is None:
            return gestures

        # converte dado de BGR -> RGB PRO MEDIA PIPE
        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        # Timestamp crescente
        timestamp_ms = int(time.monotonic() * 1000)

        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1

        self.last_timestamp_ms = timestamp_ms

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if not result.hand_landmarks:
            return gestures

        # Processa todas as mãos detectadas
        for i, hand in enumerate(result.hand_landmarks):

            # Descobre se essa mão é esquerda ou direita
            handedness = result.handedness[i][0].category_name.lower()

            # Alguns modelos retornam "Left"/"Right"
            if handedness == "left":
                hand_name = "left"
            elif handedness == "right":
                hand_name = "right"
            else:
                continue

            # --------------------------------------------
            # LANDMARKS
            # --------------------------------------------

            # 0 = punho
            wrist = hand[0]

            # 9 = base do dedo médio
            middle_mcp = hand[9]

            # Vetor punho -> base do dedo médio
            dx = middle_mcp.x - wrist.x
            dy = middle_mcp.y - wrist.y
            dz = middle_mcp.z - wrist.z

            gesture = self._classify_direction(
                dx,
                dy,
                dz
            )

            gestures[hand_name] = gesture

        return gestures

    def _classify_direction(self, dx, dy, dz):

        """
        Classifica a inclinação da mão.

        O drone estará de frente para a pessoa.

        Portanto:

            mão da direita da pessoa -> RIGHT
            mão da esquerda da pessoa -> LEFT

        Y:

            para cima -> UP
            para baixo -> DOWN

        Z:

            em direção ao drone -> FORWARD
            afastando-se do drone -> BACKWARD
        """

        # ------------------------------------------------
        # X
        # ------------------------------------------------

        # Como o drone está de frente para a pessoa,
        # invertemos o eixo X da imagem.
        dx_human = -dx

        abs_x = abs(dx_human)
        abs_y = abs(dy)
        abs_z = abs(dz)

        maior = max(
            abs_x,
            abs_y,
            abs_z
        )

        # Pequenas inclinações = nenhuma ação

        if maior < MIN_MOVEMENT:
            return HandGesture.NONE

        # Analisa se a inclinação em um eixo é suficiente maior que os outros eixos

        # ------------------------------------------------
        # LEFT / RIGHT
        # ------------------------------------------------

        if (
            abs_x == maior
            and abs_x > abs_y * DOMINANCE_RATIO
            and abs_x > abs_z * DOMINANCE_RATIO
        ):

            if dx_human > 0:
                return HandGesture.RIGHT

            else:
                return HandGesture.LEFT

        # ------------------------------------------------
        # UP / DOWN
        # ------------------------------------------------

        if (
            abs_y == maior
            and abs_y > abs_x * DOMINANCE_RATIO
            and abs_y > abs_z * DOMINANCE_RATIO
        ):

            # Coordenada Y da imagem:
            #
            # menor = cima
            # maior  = baixo

            if dy < 0:
                return HandGesture.UP

            else:
                return HandGesture.DOWN

        # ------------------------------------------------
        # FORWARD / BACKWARD
        # ------------------------------------------------

        if (
            abs_z == maior
            and abs_z > abs_x * DOMINANCE_RATIO
            and abs_z > abs_y * DOMINANCE_RATIO
        ):

            # z menor = mais próximo da câmera
            #
            # câmera está no drone

            if dz < 0:
                return HandGesture.FORWARD

            else:
                return HandGesture.BACKWARD

        return HandGesture.NONE

    def close(self):
        self.landmarker.close()
