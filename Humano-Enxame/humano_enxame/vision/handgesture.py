# from pathlib import Path
# from ultralytics import YOLO


# class HAND_DETECTOR:
#     def __init__(self, model_path=None):
#         if model_path is None:
#             model_path = (
#                 "/home/pedro-duarte/cbr-2026/Humano-Enxame/humano_enxame/vision/runs/hand_pose/weights/best.pt"
#             )

#         self.model = YOLO(str(model_path))
#         self.confidence = 0.5
#         self.keypoint_confidence = 0.25

#     def detect(self, image) -> list[int] | None:

#         results = self.model.predict(
#             source=image,
#             conf=self.confidence,
#             verbose=False
#         )

#         result = results[0]

#         if result.keypoints is None or result.boxes is None:
#             return None

#         if len(result.boxes) != 2:
#             return None

#         keypoints = result.keypoints.xy.cpu().numpy()
#         kp_conf = result.keypoints.conf

#         if keypoints.shape[1] != 21:
#             raise ValueError("O modelo precisa retornar 21 keypoints por mão.")

#         if kp_conf is None:
#             return None

#         kp_conf = kp_conf.cpu().numpy()

#         # Ordena as mãos pela posição horizontal do pulso
#         order = keypoints[:, 0, 0].argsort()

#         hand_left = keypoints[order[0]]
#         hand_right = keypoints[order[1]]

#         required_points = [3, 4, 6, 8, 10, 12, 14, 16, 18, 20]

#         for hand_index in order:
#             for point_index in required_points:
#                 if kp_conf[hand_index][point_index] < self.keypoint_confidence:
#                     return None

#         # Mão à esquerda da imagem
#         index_up_left = hand_left[8][1] < hand_left[6][1]
#         middle_up_left = hand_left[12][1] < hand_left[10][1]
#         ring_up_left = hand_left[16][1] < hand_left[14][1]
#         pinky_up_left = hand_left[20][1] < hand_left[18][1]
#         thumb_up_left = hand_left[3][0] < hand_left[4][0]

#         # Mão à direita da imagem
#         index_up_right = hand_right[8][1] < hand_right[6][1]
#         middle_up_right = hand_right[12][1] < hand_right[10][1]
#         ring_up_right = hand_right[16][1] < hand_right[14][1]
#         pinky_up_right = hand_right[20][1] < hand_right[18][1]
#         thumb_up_right = hand_right[4][0] < hand_right[3][0]

#         return [
#             int(pinky_up_left),
#             int(ring_up_left),
#             int(middle_up_left),
#             int(index_up_left),
#             int(thumb_up_left),

#             int(thumb_up_right),
#             int(index_up_right),
#             int(middle_up_right),
#             int(ring_up_right),
#             int(pinky_up_right)
#         ]
import mediapipe as mp

Hands = mp.solutions.hands.Hands
HandLandmark = mp.solutions.hands.HandLandmark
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
