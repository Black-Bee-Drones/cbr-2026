#!/usr/bin/env python3
"""Teste pela webcam dos modelos YOLO + MobileNetV4 usados nos gestos."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import timm
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_HAND_MODEL = ROOT / "models" / "hand_detector" / "detector-treino-solis.pt"
DEFAULT_CLASSIFIER_MODEL = ROOT / "models" / "gesture_classifier" / "classificador-treino-solis.pt"


class GestureTester:
    """Replica _detection_unpacking e _choose_command do HumanGuided enviado."""

    def __init__(
        self,
        detector_path: Path,
        classifier_path: Path,
        min_det_conf: float = 0.5,
        min_cls_conf: float = 0.5,
        device: Optional[str] = None,
        imgsz: int = 416,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.min_det_conf = min_det_conf
        self.min_cls_conf = min_cls_conf
        self.imgsz = imgsz
        self.hand_detector = YOLO(str(detector_path))

        # Os dados de treino e a arquitetura são lidos do checkpoint.
        checkpoint = torch.load(
            classifier_path, map_location="cpu", weights_only=True
        )
        self.classes = checkpoint["classes"]
        self.crop_size = checkpoint["tamanho"]
        # Alguns checkpoints (ex.: classificador-treino-solis.pt) não salvam o
        # padding; nesse caso usa 0.15, o mesmo valor salvo no best.pt.
        self.padding = checkpoint.get("padding", 0.15)
        self.mean = np.array(checkpoint["media"], dtype=np.float32)
        self.std = np.array(checkpoint["desvio"], dtype=np.float32)

        self.classifier = timm.create_model(
            checkpoint["modelo"],
            pretrained=False,
            num_classes=len(self.classes),
        )
        self.classifier.load_state_dict(checkpoint["state_dict"])
        self.classifier.to(self.device).eval()

        self.detections: list[dict] = []
        self.gestures: Optional[tuple[Optional[str], Optional[str]]] = None

    def _crop_hand(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        """Aplica padding proporcional à caixa, limitado às bordas da imagem."""
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(value) for value in box)
        pad_x = int((x2 - x1) * self.padding)
        pad_y = int((y2 - y1) * self.padding)
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
        crop = frame[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    def _preprocess(self, crop_bgr: np.ndarray) -> torch.Tensor:
        """Converte BGR para tensor RGB normalizado conforme os metadados."""
        crop = cv2.resize(
            crop_bgr,
            (self.crop_size, self.crop_size),
            interpolation=cv2.INTER_LINEAR,
        )
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        crop = (crop - self.mean) / self.std
        return torch.from_numpy(crop.transpose(2, 0, 1))

    def detection_unpacking(
        self, frame: np.ndarray
    ) -> Optional[tuple[Optional[str], Optional[str]]]:
        """Retorna gestos (mão direita, mão esquerda), ou None se faltar mão."""
        self.detections = []
        self.gestures = None
        result = self.hand_detector(
            frame, conf=self.min_det_conf, verbose=False,
            imgsz=self.imgsz, max_det=4,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return None

        confidences = result.boxes.conf.cpu().numpy()
        top2 = np.argsort(-confidences)[:2]
        boxes = result.boxes.xyxy.cpu().numpy()[top2].astype(int)
        selected = sorted(
            zip(boxes, top2), key=lambda item: (item[0][0] + item[0][2]) / 2
        )

        tensors = []
        for position, (box, detector_index) in enumerate(selected):
            crop = self._crop_hand(frame, box)
            x1, y1, x2, y2 = (int(value) for value in box)
            self.detections.append(
                {
                    "box": (x1, y1, x2, y2),
                    "hand": "direita" if position == 0 else "esquerda",
                    "det_conf": float(confidences[detector_index]),
                    "label": None,
                    "cls_conf": None,
                }
            )
            if crop is None:
                return None
            tensors.append(self._preprocess(crop))

        # Mostra as caixas mesmo com uma mão; para inferir gestos são necessárias duas.
        if len(tensors) < 2:
            return None

        batch = torch.stack(tensors).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.classifier(batch), dim=1)
        confidences, indices = probabilities.max(dim=1)

        labels = []
        for detection, index, confidence in zip(
            self.detections, indices.tolist(), confidences.tolist()
        ):
            label = self.classes[index] if confidence >= self.min_cls_conf else None
            detection["label"] = label
            detection["cls_conf"] = float(confidence)
            labels.append(label)

        self.gestures = (labels[0], labels[1])
        return self.gestures

    def choose_command(self, frame: np.ndarray) -> str:
        """Mapeamento de gestos para comandos enviado pelo usuário."""
        match self.detection_unpacking(frame):
            case ("l", "l"):
                return "Land"
            case ("indicador", "indicador"):
                return "Up"
            case ("fechada", "fechada"):
                return "Down"
            case ("fechada", "l"):
                return "Foreward"
            case ("aberta", "l"):
                return "Backward"
            case ("aberta", "fechada"):
                return "Left"
            case ("fechada", "aberta"):
                return "Right"
            case ("fechada", "indicador"):
                return "Yawl_left"
            case ("indicador", "fechada"):
                return "Yawl_right"
            case _:
                return "Nothing"


def draw_overlay(
    frame: np.ndarray,
    tester: GestureTester,
    command: str,
    *,
    detections: Optional[list[dict]] = None,
    gestures: Optional[tuple[Optional[str], Optional[str]]] = None,
    inference_fps: float = 0.0,
    display_fps: float = 0.0,
) -> np.ndarray:
    image = frame.copy()
    detections = tester.detections if detections is None else detections
    gestures = tester.gestures if gestures is None else gestures
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        label = detection["label"] or "gesto incerto"
        color = (40, 220, 40) if detection["label"] else (0, 180, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = f"Mao {detection['hand']}: {label}"
        if detection["cls_conf"] is not None:
            text += f" {detection['cls_conf']:.2f}"
        text += f" (det {detection['det_conf']:.2f})"
        cv2.putText(
            image,
            text,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    right, left = gestures or (None, None)
    lines = [
        f"Comando: {command}",
        f"Gestos D | E: {right or '-'} | {left or '-'}",
        f"Inferencia: {inference_fps:.1f} FPS | Tela: {display_fps:.1f} FPS",
        "Q/ESC: sair",
    ]
    panel_width = min(390, image.shape[1] - 20)
    panel_height = 116
    x1, y1 = image.shape[1] - panel_width - 10, 10
    roi = image[y1:y1 + panel_height, x1:x1 + panel_width]
    if roi.size:
        image[y1:y1 + panel_height, x1:x1 + panel_width] = cv2.addWeighted(
            roi, 0.25, np.zeros_like(roi), 0.75, 0
        )
    for row, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (x1 + 9, y1 + 22 + row * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return image


class AsyncInference:
    """Executa uma inferencia por vez e mantem somente o quadro mais recente."""

    def __init__(self, tester: GestureTester) -> None:
        self.tester = tester
        self._condition = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._sequence = 0
        self._stopping = False
        self._detections: list[dict] = []
        self._gestures: Optional[tuple[Optional[str], Optional[str]]] = None
        self._command = "Nothing"
        self._inference_fps = 0.0
        self._error: Optional[str] = None
        self._thread = threading.Thread(
            target=self._run, name="gesture-inference", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, frame: np.ndarray) -> None:
        with self._condition:
            self._frame = frame.copy()
            self._sequence += 1
            self._condition.notify()

    def snapshot(self):
        with self._condition:
            return (
                [dict(d) for d in self._detections],
                self._gestures,
                self._command,
                self._inference_fps,
                self._error,
            )

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        processed_sequence = 0
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stopping or self._sequence != processed_sequence
                )
                if self._stopping:
                    return
                frame = self._frame
                processed_sequence = self._sequence

            if frame is None:
                continue
            started = time.perf_counter()
            try:
                command = self.tester.choose_command(frame)
            except Exception as exc:
                with self._condition:
                    self._error = f"{type(exc).__name__}: {exc}"
                return
            elapsed = max(time.perf_counter() - started, 1e-9)
            detections = [dict(d) for d in self.tester.detections]
            gestures = self.tester.gestures
            with self._condition:
                self._detections = detections
                self._gestures = gestures
                self._command = command
                self._inference_fps = 1.0 / elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0,
                        help="índice da webcam OpenCV (padrão: 0)")
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    parser.add_argument("--classifier-model", type=Path,
                        default=DEFAULT_CLASSIFIER_MODEL)
    parser.add_argument("--min-det-conf", type=float, default=0.5)
    parser.add_argument("--min-cls-conf", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=416,
                        help="resolucao YOLO; use 640 para priorizar precisao")
    parser.add_argument("--torch-threads", type=int, default=min(4, os.cpu_count() or 1),
                        help="threads de CPU do PyTorch")
    parser.add_argument("--device", default=None,
                        help="por exemplo: cpu, cuda ou cuda:0")
    args = parser.parse_args()

    for model_path in (args.hand_model, args.classifier_model):
        if not model_path.is_file():
            print(f"Modelo não encontrado: {model_path}")
            return 1

    torch.set_num_threads(max(1, args.torch_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print("Carregando os modelos; a primeira inicializacao pode demorar...", flush=True)
    tester = GestureTester(
        args.hand_model,
        args.classifier_model,
        min_det_conf=args.min_det_conf,
        min_cls_conf=args.min_cls_conf,
        device=args.device,
        imgsz=args.imgsz,
    )
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        print(f"Não foi possível abrir a webcam de índice {args.camera}.")
        return 1

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    inference = AsyncInference(tester)
    inference.start()
    print(
        f"Dispositivo: {tester.device}; YOLO imgsz={args.imgsz}; "
        f"threads CPU={max(1, args.torch_threads)}; "
        f"webcam={int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
        f"{int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))}."
    )

    print("Teste iniciado. Pressione Q ou ESC na janela para sair.")
    display_fps = 0.0
    previous_frame_time = time.perf_counter()
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Falha ao capturar imagem da webcam.")
                break
            inference.submit(frame)
            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous_frame_time, 1e-9)
            display_fps = instant_fps if display_fps == 0 else 0.8 * display_fps + 0.2 * instant_fps
            previous_frame_time = now
            detections, gestures, command, inference_fps, inference_error = inference.snapshot()
            if inference_error:
                print(f"Erro durante a inferencia: {inference_error}")
                return 1
            cv2.imshow(
                "Teste de gestos",
                draw_overlay(
                    frame, tester, command, detections=detections,
                    gestures=gestures, inference_fps=inference_fps,
                    display_fps=display_fps,
                ),
            )
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        inference.stop()
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
