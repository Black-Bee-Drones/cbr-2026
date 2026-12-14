"""Hand boxes with poses + telemetry panel for the judge / debug frames."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:
    from interaction.utils.recognizer import GestureReading

_GREEN = (88, 205, 54)
_ORANGE = (0, 165, 255)
_GREY = (160, 160, 160)
_WHITE = (255, 255, 255)
_RED = (0, 0, 255)


def draw_hands(image: np.ndarray, reading: GestureReading) -> np.ndarray:
    for hand in reading.hands:
        color = (_GREEN if hand.side == "esq" else _ORANGE) if hand.valid else _GREY
        x1, y1, x2, y2 = hand.box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"{hand.side} {hand.pose} {hand.pose_conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y = max(th + 4, y1 - 6)
        cv2.rectangle(image, (x1, y - th - 4), (x1 + tw + 4, y + 4), color, -1)
        cv2.putText(
            image, label, (x1 + 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA
        )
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
