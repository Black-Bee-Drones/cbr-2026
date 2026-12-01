"""Controller overlay on a detection frame (adapted from mapping_v2 utils/overlay.py)."""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

_YELLOW = (0, 255, 255)
_RED = (0, 0, 255)
_MAGENTA = (255, 0, 255)
_WHITE = (255, 255, 255)

Point2 = tuple[float, float]


def draw_overlay(
    image: np.ndarray,
    lines: Sequence[str],
    center: Point2,
    target_px: Optional[Point2] = None,
    cmd_body: Optional[Point2] = None,
    vel_limit: float = 0.44,
    arrow_px: int = 80,
) -> np.ndarray:
    """Telemetry panel, image setpoint, error vector and commanded velocity.

    `cmd_body` is (vx forward, vy left) in m/s. Forward is image up and left is
    image left (down camera, image top = nose), so the magenta arrow shows
    where the drone is being sent.
    """
    out = image.copy()
    h, w = out.shape[:2]
    cx, cy = int(round(center[0])), int(round(center[1]))

    cv2.drawMarker(out, (cx, cy), _YELLOW, cv2.MARKER_CROSS, 30, 2)

    if target_px is not None:
        tx, ty = int(round(target_px[0])), int(round(target_px[1]))
        cv2.circle(out, (tx, ty), 8, _RED, 2)
        cv2.arrowedLine(out, (cx, cy), (tx, ty), _RED, 2, tipLength=0.15)

    if cmd_body is not None:
        lim = max(vel_limit, 1e-6)
        ax = int(np.clip(-cmd_body[1] / lim, -1.0, 1.0) * arrow_px)
        ay = int(np.clip(-cmd_body[0] / lim, -1.0, 1.0) * arrow_px)
        if ax or ay:
            cv2.arrowedLine(out, (cx, cy), (cx + ax, cy + ay), _MAGENTA, 3, tipLength=0.25)

    scale = max(0.45, h / 1000.0)
    thick = 1 if scale < 0.8 else 2
    line_h = int(28 * scale) + 4
    pad = 6
    if lines:
        panel_w = min(
            w,
            max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] for s in lines)
            + 2 * pad,
        )
        panel_h = min(h, line_h * len(lines) + pad)
        roi = out[0:panel_h, 0:panel_w]
        out[0:panel_h, 0:panel_w] = cv2.addWeighted(roi, 0.4, np.zeros_like(roi), 0.6, 0)
        for i, s in enumerate(lines):
            cv2.putText(
                out, s, (pad, line_h * (i + 1) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, scale, _WHITE, thick, cv2.LINE_AA,
            )

    legend = [("setpoint", _YELLOW), ("error", _RED), ("cmd vel", _MAGENTA)]
    for i, (name, col) in enumerate(legend):
        y = h - 10 - i * line_h
        cv2.rectangle(out, (pad, y - int(14 * scale)), (pad + 14, y), col, -1)
        cv2.putText(
            out, name, (pad + 22, y), cv2.FONT_HERSHEY_SIMPLEX, scale, _WHITE, thick, cv2.LINE_AA
        )
    return out
