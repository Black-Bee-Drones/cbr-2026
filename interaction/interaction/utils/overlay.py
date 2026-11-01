"""Hand skeleton + telemetry panel for the judge / debug frames."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from interaction.utils.gestures import RIGHT

if TYPE_CHECKING:
    from interaction.utils.recognizer import GestureReading

# MediaPipe hand connections (21 landmarks)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
_FINGERTIPS = (4, 8, 12, 16, 20)

_GREEN = (88, 205, 54)
_ORANGE = (0, 165, 255)
_WHITE = (255, 255, 255)
_RED = (0, 0, 255)


def draw_hands(image: np.ndarray, reading: GestureReading) -> np.ndarray:
    for hand in reading.hands:
        color = _GREEN if hand.side == RIGHT else _ORANGE
        pts = hand.landmarks_px
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            up = i in _FINGERTIPS and hand.fingers[_FINGERTIPS.index(i)]
            cv2.circle(image, p, 6 if up else 3, _WHITE if up else color, -1, cv2.LINE_AA)
        x = min(p[0] for p in pts)
        y = max(12, min(p[1] for p in pts) - 10)
        label = f"{'DIREITA' if hand.side == RIGHT else 'ESQUERDA'} " + "".join(
            str(f) for f in hand.fingers
        )
        cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return image


def draw_panel(image: np.ndarray, lines: Sequence[str], progress: float = 0.0) -> np.ndarray:
    h, w = image.shape[:2]
    scale, thick, pad = 0.55, 1, 6
    line_h = int(28 * scale) + 4
    if lines:
        panel_w = min(
            w,
            max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] for s in lines)
            + 2 * pad,
        )
        panel_h = min(h, line_h * len(lines) + pad)
        roi = image[0:panel_h, 0:panel_w]
        image[0:panel_h, 0:panel_w] = cv2.addWeighted(roi, 0.4, np.zeros_like(roi), 0.6, 0)
        for i, s in enumerate(lines):
            cv2.putText(
                image, s, (pad, line_h * (i + 1) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, scale, _WHITE, thick, cv2.LINE_AA,
            )
    if progress > 0.0:
        bar_w = int((w - 2 * pad) * min(progress, 1.0))
        color = _GREEN if progress >= 1.0 else _RED
        cv2.rectangle(image, (pad, h - 14), (pad + bar_w, h - 6), color, -1)
    return image


def annotate(reading: GestureReading, lines: Sequence[str], progress: float = 0.0) -> np.ndarray:
    image = reading.image.copy()
    draw_hands(image, reading)
    return draw_panel(image, lines, progress)
