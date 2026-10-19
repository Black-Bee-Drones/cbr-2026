from mediapipe.python.solutions.hands import Hands, HandLandmark

#NOTE IMPORTAR  DRONE PARA CONSEGUIR MEXER ELE NO MOVER

class HAND_DETECTOR:
    def __init__(self):
        self.hands = Hands()

    def detect(self, image) -> list[int]:
        """
        Detecta quais dedos estão levantados.

        Retorno:
            [polegar, indicador, médio, anelar, mínimo]

        Cada valor:
            1 -> levantado
            0 -> abaixado
        """

        result = self.hands.process(image)

        if (
            not result.multi_hand_landmarks
            or len(result.multi_hand_landmarks) != 2
        ):
            return None

        hand_left = result.multi_hand_landmarks[0].landmark
        hand_right = result.multi_hand_landmarks[1].landmark

        if hand_left[HandLandmark.WRIST].x > hand_right[HandLandmark.WRIST].x:
            hand_left, hand_right = hand_right, hand_left

        index_up_left = hand_left[HandLandmark.INDEX_FINGER_TIP].y < hand_left[HandLandmark.INDEX_FINGER_PIP].y
        middle_up_left = hand_left[HandLandmark.MIDDLE_FINGER_TIP].y < hand_left[HandLandmark.MIDDLE_FINGER_PIP].y
        ring_up_left = hand_left[HandLandmark.RING_FINGER_TIP].y < hand_left[HandLandmark.RING_FINGER_PIP].y
        pinky_up_left = hand_left[HandLandmark.PINKY_TIP].y < hand_left[HandLandmark.PINKY_PIP].y
        thumb_up_left = hand_left[HandLandmark.THUMB_IP].x < hand_left[HandLandmark.THUMB_TIP].x

        index_up_right = hand_right[HandLandmark.INDEX_FINGER_TIP].y < hand_right[HandLandmark.INDEX_FINGER_PIP].y
        middle_up_right = hand_right[HandLandmark.MIDDLE_FINGER_TIP].y < hand_right[HandLandmark.MIDDLE_FINGER_PIP].y
        ring_up_right = hand_right[HandLandmark.RING_FINGER_TIP].y < hand_right[HandLandmark.RING_FINGER_PIP].y
        pinky_up_right = hand_right[HandLandmark.PINKY_TIP].y < hand_right[HandLandmark.PINKY_PIP].y
        thumb_up_right = hand_right[HandLandmark.THUMB_TIP].x < hand_right[HandLandmark.THUMB_IP].x

        return [
            int(pinky_up_left),
            int(ring_up_left),
            int(middle_up_left),
            int(index_up_left),
            int(thumb_up_left),

            int(thumb_up_right),
            int(index_up_right),
            int(middle_up_right),
            int(ring_up_right),
            int(pinky_up_right),
        ]
        