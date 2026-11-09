#!/usr/bin/env python3
"""Webcam tester for the hand and gesture models used by HumanGuided."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

# Permite importar o pacote humano_enxame mesmo ao executar este arquivo direto.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from humano_enxame.constants import CROP_SIZE, MIN_CLS_CONF, MIN_DET_CONF


HAND_MODEL = ROOT / "models" / "hand_detector" / "best.pt"
GESTURE_MODEL = ROOT / "models" / "gesture_classifier" / "best.pt"


class GestureTester:
    """Replicate HumanGuided's detection_unpacking and choose_command logic."""

    def __init__(self) -> None:
        self.hand_detector = YOLO(str(HAND_MODEL))
        self.gesture_classifier = YOLO(str(GESTURE_MODEL))
        self.detections: list[dict] = []
        self.gestures: Optional[tuple[Optional[str], Optional[str]]] = None

    def detection_unpacking(
        self, frame: np.ndarray
    ) -> Optional[tuple[Optional[str], Optional[str]]]:
        """Classify the two most confident hands, ordered left to right."""
        self.detections = []
        self.gestures = None
        result = self.hand_detector(frame, conf=MIN_DET_CONF, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return None

        confidences = result.boxes.conf.cpu().numpy()
        top = np.argsort(-confidences)[:2]
        boxes = result.boxes.xyxy.cpu().numpy()[top].astype(int)
        hands = sorted(
            zip(boxes, top), key=lambda item: (item[0][0] + item[0][2]) / 2
        )

        height, width = frame.shape[:2]
        crops = []
        for box, index in hands:
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            self.detections.append({
                "box": (x1, y1, x2, y2),
                "det_conf": float(confidences[index]),
                "gesture": None,
                "gesture_conf": None,
            })
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return None
            crops.append(cv2.resize(crop, (CROP_SIZE, CROP_SIZE)))

        # HumanGuided classifies only when both hands are detected.
        if len(crops) < 2:
            return None

        results = self.gesture_classifier(crops, verbose=False)
        labels = []
        for hand, result in zip(self.detections, results):
            index = result.probs.top1
            confidence = float(result.probs.top1conf)
            label = result.names[index] if confidence >= MIN_CLS_CONF else None
            hand["gesture"] = label
            hand["gesture_conf"] = confidence
            labels.append(label)

        self.gestures = (labels[0], labels[1])
        return self.gestures

    def choose_command(self, frame: np.ndarray) -> str:
        """Map gesture pairs to commands exactly as HumanGuided does."""
        match self.detection_unpacking(frame):
            case ("ok", "ok"):
                return "Land"
            case ("indicador", "indicador"):
                return "Up"
            case ("punho", "punho"):
                return "Down"
            case ("polegar_indicador", "polegar_indicador"):
                return "Foreward"
            case ("rock", "rock"):
                return "Backward"
            case ("polegar", "aberta"):
                return "Left"
            case ("aberta", "polegar"):
                return "Right"
            case ("punho", "mindinho"):
                return "Yawl_left"
            case ("mindinho", "punho"):
                return "Yawl_right"
            case ("medio_anilar_minimo", "medio_anilar_minimo"):
                return "Return"
            case _:
                return "Nothing"


def draw_overlay(frame: np.ndarray, tester: GestureTester, command: str) -> np.ndarray:
    image = frame.copy()
    for index, hand in enumerate(tester.detections, start=1):
        x1, y1, x2, y2 = hand["box"]
        gesture = hand["gesture"] or "gesto incerto"
        color = (40, 220, 40) if hand["gesture"] else (0, 180, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"Mao {index}: {gesture}"
        if hand["gesture_conf"] is not None:
            label += f" {hand['gesture_conf']:.2f}"
        label += f" (det {hand['det_conf']:.2f})"
        cv2.putText(image, label, (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    left, right = tester.gestures or (None, None)
    lines = [
        f"Comando: {command}",
        f"Gestos (esq. -> dir.): {left or '-'} | {right or '-'}",
        "Q/ESC: sair",
    ]
    panel_w, panel_h = min(410, image.shape[1] - 20), 94
    x1, y1 = image.shape[1] - panel_w - 10, 10
    roi = image[y1:y1 + panel_h, x1:x1 + panel_w]
    if roi.size:
        image[y1:y1 + panel_h, x1:x1 + panel_w] = cv2.addWeighted(
            roi, 0.25, np.zeros_like(roi), 0.75, 0
        )
    for row, line in enumerate(lines):
        cv2.putText(image, line, (x1 + 9, y1 + 25 + row * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0,
                        help="índice da webcam OpenCV (padrão: 0)")
    args = parser.parse_args()

    for model in (HAND_MODEL, GESTURE_MODEL):
        if not model.is_file():
            print(f"Modelo não encontrado: {model}")
            return 1

    tester = GestureTester()
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        print(f"Não foi possível abrir a webcam de índice {args.camera}.")
        return 1

    print("Teste iniciado. Pressione Q ou ESC na janela para sair.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Falha ao capturar imagem da webcam.")
                break
            command = tester.choose_command(frame)
            cv2.imshow("Teste de gestos", draw_overlay(frame, tester, command))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
