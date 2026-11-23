#!/usr/bin/env python3
"""Teste pela webcam dos gestos do HumanGuided.

O modo vem do pose_mode do config.py (ou de --mode):
    pose  -> YOLO-pose + ArmGestureDetector (gestos de braço)
    hands -> YOLO + MobileNetV4 (gestos de mão)
"""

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
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = ROOT / "humano_enxame"
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from arm_gesture_detector import ArmGestureDetector  # noqa: E402
from config import Config  # noqa: E402

DEFAULT_POSE_MODEL = ROOT / "models" / "pose" / "yolo11n-pose.pt"
DEFAULT_HAND_MODEL = ROOT / "models" / "hand_detector" / "best.pt"
DEFAULT_CLASSIFIER_MODEL = ROOT / "models" / "gesture_classifier" / "classificador-treino-solis.pt"


# Braços no COCO-17, esquerda/direita DA PESSOA
LEFT_ARM = ((5, 7), (7, 9))
RIGHT_ARM = ((6, 8), (8, 10))
COLOR_LEFT = (255, 160, 0)    # azul (BGR)
COLOR_RIGHT = (0, 140, 255)   # laranja (BGR)


class PoseTester:
    """Replica o ramo pose_mode do _choose_command do HumanGuided."""

    def __init__(
        self,
        pose_path: Path,
        config: Config,
        min_det_conf: float = 0.5,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.min_det_conf = min_det_conf
        self.arm_detector = ArmGestureDetector(str(pose_path), device=self.device)
        self.detections: list[dict] = []
        self.gestures: Optional[tuple[Optional[str], Optional[str]]] = None

    def choose_command(self, frame: np.ndarray) -> str:
        detector = self.arm_detector
        command = detector.detect(frame, self.min_det_conf)

        self.gestures = detector._last_states
        self.detections = []
        if detector._last_kpts is not None:
            self.detections.append(
                {
                    "box": tuple(detector._last_boxes[0]),
                    "kpts": detector._last_kpts,
                    "kconf": detector._last_kconf,
                    "raw": detector._last_raw_gesture,
                }
            )

        if command == "Camera_switch" and not self.config.camera_switch_enabled:
            return "Nothing"
        return command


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
        import timm  # só o modo mãos precisa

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
        """Mesmo mapeamento (mão direita, mão esquerda) do HumanGuided."""
        match self.detection_unpacking(frame):
            case ("l", "l"):
                return "Land"
            case ("indicador", "indicador"):
                return "Up"
            case ("fechada", "fechada"):
                return "Down"
            case ("l", "fechada"):
                return "Foreward"
            case ("l", "aberta"):
                return "Backward"
            case ("fechada", "aberta"):
                return "Left"
            case ("aberta", "fechada"):
                return "Right"
            case ("indicador", "fechada"):
                return "Yawl_left"
            case ("fechada", "indicador"):
                return "Yawl_right"
            case ("indicador", "l"):
                return "Return"
            case _:
                return "Nothing"


def draw_panel(image: np.ndarray, lines: list[str]) -> None:
    panel_width = min(390, image.shape[1] - 20)
    panel_height = 8 + 27 * len(lines)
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
    draw_panel(image, lines)
    return image


def draw_pose_overlay(
    frame: np.ndarray,
    tester: PoseTester,
    command: str,
    *,
    detections: list[dict],
    gestures: Optional[tuple[Optional[str], Optional[str]]],
    inference_fps: float = 0.0,
    display_fps: float = 0.0,
) -> np.ndarray:
    image = frame.copy()
    min_kpt_conf = tester.arm_detector.pose_cfg.min_kpt_conf
    raw = None
    for detection in detections:
        raw = detection["raw"]
        x1, y1, x2, y2 = detection["box"]
        cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 40), 2)
        kpts, ok = detection["kpts"], detection["kconf"] >= min_kpt_conf
        for arm, color in ((LEFT_ARM, COLOR_LEFT), (RIGHT_ARM, COLOR_RIGHT)):
            for a, b in arm:
                if ok[a] and ok[b]:
                    cv2.line(image, tuple(map(int, kpts[a])), tuple(map(int, kpts[b])),
                             color, 3, cv2.LINE_AA)
            for i in {i for pair in arm for i in pair}:
                if ok[i]:
                    cv2.circle(image, tuple(map(int, kpts[i])), 6, color, -1, cv2.LINE_AA)

    left, right = gestures or (None, None)
    draw_panel(image, [
        f"Comando: {command}",
        f"Gesto pose: {raw or '-'}",
        f"Braco E | D: {left or '-'} | {right or '-'}",
        f"Inferencia: {inference_fps:.1f} FPS | Tela: {display_fps:.1f} FPS",
        "Q/ESC: sair",
    ])
    return image


class AsyncInference:
    """Executa uma inferencia por vez e mantem somente o quadro mais recente."""

    def __init__(self, tester: GestureTester | PoseTester) -> None:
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


def _parse_camera(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--camera", type=_parse_camera, default=0,
                        help="índice da webcam ou caminho /dev/v4l/by-id/... (padrão: 0)")
    parser.add_argument("--mode", choices=("config", "pose", "hands"), default="config",
                        help="config = usa o pose_mode do config.py (padrão)")
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    parser.add_argument("--classifier-model", type=Path,
                        default=DEFAULT_CLASSIFIER_MODEL)
    parser.add_argument("--min-det-conf", type=float, default=None,
                        help="padrão: min_det_conf do config.py")
    parser.add_argument("--min-cls-conf", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=416,
                        help="[hands] resolucao YOLO; use 640 para priorizar precisao")
    parser.add_argument("--torch-threads", type=int, default=min(4, os.cpu_count() or 1),
                        help="threads de CPU do PyTorch")
    parser.add_argument("--device", default=None,
                        help="por exemplo: cpu, cuda ou cuda:0")
    args = parser.parse_args()

    config = Config()
    pose_mode = config.pose_mode if args.mode == "config" else args.mode == "pose"
    min_det_conf = config.min_det_conf if args.min_det_conf is None else args.min_det_conf

    model_paths = (
        (args.pose_model,) if pose_mode else (args.hand_model, args.classifier_model)
    )
    for model_path in model_paths:
        if not model_path.is_file():
            print(f"Modelo não encontrado: {model_path}")
            return 1

    torch.set_num_threads(max(1, args.torch_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print("Carregando os modelos; a primeira inicializacao pode demorar...", flush=True)
    if pose_mode:
        tester = PoseTester(
            args.pose_model, config, min_det_conf=min_det_conf, device=args.device
        )
        draw = draw_pose_overlay
    else:
        tester = GestureTester(
            args.hand_model,
            args.classifier_model,
            min_det_conf=min_det_conf,
            min_cls_conf=args.min_cls_conf,
            device=args.device,
            imgsz=args.imgsz,
        )
        draw = draw_overlay
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        print(f"Não foi possível abrir a webcam {args.camera}.")
        return 1

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    inference = AsyncInference(tester)
    inference.start()
    print(
        f"Modo: {'POSE' if pose_mode else 'MAOS'}; Dispositivo: {tester.device}; "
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
                draw(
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
