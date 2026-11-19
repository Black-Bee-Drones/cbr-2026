"""Salvamento assíncrono de imagens (normal e com overlay de detecção).

Roda numa thread própria para não atrasar o loop de controle. Qualquer erro
de escrita é apenas logado; nunca é propagado para a máquina de estados.
"""

from __future__ import annotations

import atexit
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import yasmin


class ImageSaver:

    def __init__(self, base_dir: str, every_n: int = 1, max_queue: int = 64) -> None:
        session = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = Path(base_dir).expanduser() / session
        self.raw_dir = self.session_dir / "raw"
        self.overlay_dir = self.session_dir / "overlay"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.overlay_dir.mkdir(parents=True, exist_ok=True)

        self.every_n = max(1, int(every_n))
        self._counter = 0
        self.saved = 0
        self.dropped = 0
        self._queue: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=max_queue)
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="image-saver", daemon=True)
        self._thread.start()
        atexit.register(self.stop)

        yasmin.YASMIN_LOG_INFO(f"Salvando imagens em: {self.session_dir}")

    def submit(self, frame: np.ndarray, overlay: np.ndarray) -> None:
        try:
            self._counter += 1
            if (self._counter - 1) % self.every_n:
                return
            name = f"{self._counter:06d}_{datetime.now().strftime('%H%M%S_%f')}.jpg"
            self._queue.put_nowait((name, frame.copy(), overlay))
        except queue.Full:
            self.dropped += 1
        except Exception as e:  # nunca derrubar o controle por causa do salvamento
            yasmin.YASMIN_LOG_WARN(f"ImageSaver submit falhou: {e}")

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self._queue.put(None, timeout=1.0)
            self._thread.join(timeout=10.0)
        except Exception:
            pass
        print(
            f"[ImageSaver] imagens salvas: {self.saved} "
            f"(descartadas: {self.dropped}) em {self.session_dir}",
            flush=True,
        )

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            name, raw, overlay = item
            try:
                cv2.imwrite(str(self.raw_dir / name), raw)
                cv2.imwrite(str(self.overlay_dir / name), overlay)
                self.saved += 1
            except Exception as e:
                yasmin.YASMIN_LOG_WARN(f"ImageSaver falhou ao gravar {name}: {e}")


def draw_overlay(
    frame: np.ndarray,
    boxes: Sequence[Sequence[int]],
    labels: Optional[Sequence[Optional[str]]],
    confidences: Optional[Sequence[float]],
    gestures: Optional[tuple],
    command: str,
    command_times: int,
) -> np.ndarray:
    """Desenha caixas das mãos, gestos e comando sobre uma cópia do quadro."""
    image = frame.copy()
    two_hands = labels is not None and len(boxes) == 2

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(v) for v in box)
        label = labels[i] if two_hands else None
        color = (40, 220, 40) if label else (0, 180, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        if two_hands:
            hand = "direita" if i == 0 else "esquerda"
            text = f"Mao {hand}: {label or 'incerto'}"
            if confidences is not None:
                text += f" {confidences[i]:.2f}"
        else:
            text = "mao"
        cv2.putText(image, text, (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    right, left = gestures or (None, None)
    lines = [
        f"Comando: {command} ({command_times})",
        f"Gestos D | E: {right or '-'} | {left or '-'}",
        datetime.now().strftime("%H:%M:%S.%f")[:-3],
    ]
    panel_w = min(360, image.shape[1] - 20)
    panel_h = 90
    x1, y1 = 10, 10
    roi = image[y1:y1 + panel_h, x1:x1 + panel_w]
    if roi.size:
        image[y1:y1 + panel_h, x1:x1 + panel_w] = cv2.addWeighted(
            roi, 0.25, np.zeros_like(roi), 0.75, 0
        )
    for row, line in enumerate(lines):
        cv2.putText(image, line, (x1 + 9, y1 + 22 + row * 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return image


# Esqueleto COCO-17: tronco superior em destaque, resto mais fino
_UPPER_SKELETON = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10))
_OTHER_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)
_LEFT_KPTS = {5, 7, 9}    # esquerda DA PESSOA
_RIGHT_KPTS = {6, 8, 10}


def draw_pose_overlay(
    frame: np.ndarray,
    boxes: Sequence[Sequence[int]],
    keypoints: Optional[np.ndarray],
    keypoint_confs: Optional[np.ndarray],
    arm_states: Optional[tuple],
    raw_gesture: Optional[str],
    command: str,
    command_times: int,
    min_kpt_conf: float = 0.5,
) -> np.ndarray:
    """Desenha a pessoa detectada, o esqueleto do YOLO-pose e o comando."""
    image = frame.copy()
    left_color, right_color = (255, 160, 0), (0, 140, 255)   # BGR: azul / laranja
    neutral = (200, 200, 200)

    for box in boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(image, "operador", (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 40), 2, cv2.LINE_AA)

    if keypoints is not None:
        kxy = np.asarray(keypoints)
        kconf = (np.asarray(keypoint_confs) if keypoint_confs is not None
                 else np.ones(len(kxy), dtype=np.float32))
        ok = kconf >= min_kpt_conf

        def pt(i):
            return int(kxy[i][0]), int(kxy[i][1])

        for a, b in _OTHER_SKELETON:
            if a < len(kxy) and b < len(kxy) and ok[a] and ok[b]:
                cv2.line(image, pt(a), pt(b), neutral, 1, cv2.LINE_AA)
        for a, b in _UPPER_SKELETON:
            if ok[a] and ok[b]:
                if {a, b} <= _LEFT_KPTS | {5}:
                    color = left_color
                elif {a, b} <= _RIGHT_KPTS | {6}:
                    color = right_color
                else:
                    color = neutral
                cv2.line(image, pt(a), pt(b), color, 3, cv2.LINE_AA)
        for i in range(len(kxy)):
            if not ok[i]:
                continue
            color = (left_color if i in _LEFT_KPTS
                     else right_color if i in _RIGHT_KPTS else neutral)
            cv2.circle(image, pt(i), 5 if i in (_LEFT_KPTS | _RIGHT_KPTS) else 3,
                       color, -1, cv2.LINE_AA)

    left, right = arm_states or (None, None)
    lines = [
        f"Comando: {command} ({command_times})",
        f"Braco E | D: {left or '-'} | {right or '-'}",
        f"Gesto pose: {raw_gesture or '-'}",
        datetime.now().strftime("%H:%M:%S.%f")[:-3],
    ]
    panel_w = min(360, image.shape[1] - 20)
    panel_h = 117
    x1, y1 = 10, 10
    roi = image[y1:y1 + panel_h, x1:x1 + panel_w]
    if roi.size:
        image[y1:y1 + panel_h, x1:x1 + panel_w] = cv2.addWeighted(
            roi, 0.25, np.zeros_like(roi), 0.75, 0
        )
    for row, line in enumerate(lines):
        cv2.putText(image, line, (x1 + 9, y1 + 22 + row * 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return image
