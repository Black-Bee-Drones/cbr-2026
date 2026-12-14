"""Mission-frame overlays: nectar detection draw + compact HUD."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from mapping_v2.config import Config
from mapping_v2.custom_types import DetectionDict

COLOR_AIM = (255, 220, 0)
COLOR_ERR = (0, 210, 255)
COLOR_GATE = (255, 80, 220)
COLOR_ALT = (80, 220, 120)
COLOR_ALT_TARGET = (60, 60, 255)
COLOR_HUD_TITLE = (255, 240, 200)
COLOR_HUD_TEXT = (230, 230, 230)
COLOR_ACCENT = (255, 200, 60)

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Training label → overlay label
_CLASS_LABELS = {
    "targetcrossantigo": "base",
    "target_cross_antigo": "base",
    "targetcross": "base",
}


def aim_point(cfg: Config) -> Tuple[int, int]:
    return (
        int(cfg.image_center_x),
        int(cfg.image_center_y + cfg.image_offset_y),
    )


def draw_dashed_line(
    img: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash: int = 10,
    gap: int = 6,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1.0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    step = dash + gap
    n = int(length // step) + 1
    for i in range(n):
        s = i * step
        e = min(s + dash, length)
        a = (int(x1 + dx * s), int(y1 + dy * s))
        b = (int(x1 + dx * e), int(y1 + dy * e))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def draw_hud(
    img: np.ndarray,
    title: str,
    lines: Iterable[str],
    *,
    anchor: str = "tl",
) -> None:
    """Compact translucent HUD — title + short body lines."""
    body = [str(x) for x in lines if x]
    rows = [title] + body
    if not rows:
        return

    scale_t, scale_b = 0.45, 0.38
    thick_t, thick_b = 1, 1
    line_h = 15
    pad_x, pad_y = 8, 5
    accent_w = 3

    widths = []
    for i, row in enumerate(rows):
        sc, th = (scale_t, thick_t) if i == 0 else (scale_b, thick_b)
        widths.append(cv2.getTextSize(row, _FONT, sc, th)[0][0])
    panel_w = max(widths) + 2 * pad_x + accent_w
    panel_h = line_h * len(rows) + 2 * pad_y

    H, W = img.shape[:2]
    margin = 6
    if anchor == "tr":
        x0 = W - panel_w - margin
    else:
        x0 = margin
    y0 = margin
    x1, y1 = x0 + panel_w, y0 + panel_h
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(W, x1)
    y1 = min(H, y1)

    roi = img[y0:y1, x0:x1]
    if roi.size:
        dim = np.zeros_like(roi)
        cv2.addWeighted(dim, 0.52, roi, 0.48, 0, roi)

    cv2.rectangle(img, (x0, y0), (x0 + accent_w, y1), COLOR_ACCENT, -1)

    for i, row in enumerate(rows):
        sc = scale_t if i == 0 else scale_b
        th = thick_t if i == 0 else thick_b
        color = COLOR_HUD_TITLE if i == 0 else COLOR_HUD_TEXT
        y = y0 + pad_y + (i + 1) * line_h - 4
        cv2.putText(
            img,
            row,
            (x0 + accent_w + pad_x - 2, y),
            _FONT,
            sc,
            color,
            th,
            cv2.LINE_AA,
        )


def draw_aim_cross(img: np.ndarray, center: Tuple[int, int]) -> None:
    cv2.drawMarker(img, center, COLOR_AIM, cv2.MARKER_TILTED_CROSS, 18, 2)


def draw_threshold_gate(
    img: np.ndarray, center: Tuple[int, int], radius_px: float
) -> None:
    r = max(4, int(radius_px))
    cx, cy = center
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    for a, b in zip(pts, pts[1:] + pts[:1]):
        draw_dashed_line(img, a, b, COLOR_GATE, thickness=1, dash=8, gap=5)


def draw_error_arrow(
    img: np.ndarray,
    from_xy: Tuple[float, float],
    to_xy: Tuple[int, int],
) -> None:
    p0 = (int(from_xy[0]), int(from_xy[1]))
    if math.hypot(to_xy[0] - p0[0], to_xy[1] - p0[1]) < 4:
        return
    cv2.arrowedLine(
        img, p0, to_xy, COLOR_ERR, 1, tipLength=0.18, line_type=cv2.LINE_AA
    )


def draw_altitude_bar(
    img: np.ndarray,
    altitude: float,
    target_alt: float,
    *,
    alt_min: float = 0.0,
    alt_max: Optional[float] = None,
) -> None:
    H, W = img.shape[:2]
    if alt_max is None:
        alt_max = max(target_alt * 1.5, altitude * 1.2, 3.0)
    x0, x1 = W - 36, W - 22
    y0, y1 = 48, H - 48

    track = img[y0:y1, x0:x1]
    if track.size:
        dim = np.zeros_like(track)
        cv2.addWeighted(dim, 0.45, track, 0.55, 0, track)
    cv2.rectangle(img, (x0, y0), (x1, y1), (180, 180, 180), 1)

    span = max(alt_max - alt_min, 0.1)

    def alt_to_y(a: float) -> int:
        a_clamped = max(alt_min, min(alt_max, a))
        return int(y0 + ((alt_max - a_clamped) / span) * (y1 - y0))

    yt = alt_to_y(target_alt)
    draw_dashed_line(
        img, (x0 - 4, yt), (x1 + 4, yt), COLOR_ALT_TARGET, thickness=1, dash=4, gap=3
    )
    cv2.putText(
        img,
        f"{target_alt:.1f}",
        (max(2, x0 - 34), yt + 3),
        _FONT,
        0.32,
        COLOR_ALT_TARGET,
        1,
        cv2.LINE_AA,
    )
    ya = alt_to_y(altitude)
    cv2.line(img, (x0 - 4, ya), (x1 + 4, ya), COLOR_ALT, 2, cv2.LINE_AA)
    cv2.putText(
        img,
        f"{altitude:.2f}",
        (max(2, x0 - 40), ya - 3),
        _FONT,
        0.32,
        COLOR_ALT,
        1,
        cv2.LINE_AA,
    )


def _display_class_name(name: str, class_id: int = 0) -> str:
    key = (name or "").strip().lower().replace(" ", "")
    if key in _CLASS_LABELS:
        return _CLASS_LABELS[key]
    if not name:
        return "base" if class_id == 0 else f"cls{class_id}"
    return name


def _result_for_draw(result: Any, only: Optional[DetectionDict]) -> Any:
    """Subset to locked det (if any) and rewrite class labels for the HUD."""
    if result is None:
        return None
    detections = list(getattr(result, "detections", []) or [])
    if only is not None and detections:
        cx, cy = float(only["center"][0]), float(only["center"][1])
        detections = [
            min(
                detections,
                key=lambda d: (d.center[0] - cx) ** 2 + (d.center[1] - cy) ** 2,
            )
        ]
    relabeled = [
        replace(
            d,
            class_name=_display_class_name(
                getattr(d, "class_name", ""), int(getattr(d, "class_id", 0))
            ),
        )
        for d in detections
    ]
    cls = type(result)
    return cls(
        detections=relabeled,
        image=getattr(result, "image", None),
        inference_time=getattr(result, "inference_time", 0.0),
        image_path=getattr(result, "image_path", None),
        model_name=getattr(result, "model_name", None),
    )


def _draw_dets_fallback(
    frame: np.ndarray,
    dets: Sequence[DetectionDict],
    *,
    only: Optional[DetectionDict] = None,
) -> np.ndarray:
    out = frame.copy()
    items = [only] if only is not None else list(dets)
    for det in items:
        if det is None:
            continue
        bbox = det.get("bbox")
        cx, cy = int(det["center"][0]), int(det["center"][1])
        if bbox is not None and len(bbox) >= 4:
            x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
            cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_ALT, 2)
        conf = float(det.get("confidence", 0.0))
        cv2.putText(
            out,
            f"{conf:.2f}",
            (cx + 4, max(14, cy - 6)),
            _FONT,
            0.4,
            COLOR_ALT,
            1,
            cv2.LINE_AA,
        )
    return out


def annotate_detections(
    frame: np.ndarray,
    *,
    detector: Any = None,
    result: Any = None,
    dets: Optional[Sequence[DetectionDict]] = None,
    only: Optional[DetectionDict] = None,
) -> np.ndarray:
    """Draw with nectar ``draw_detections`` (color) when possible."""
    if frame is None:
        return frame

    draw_result = _result_for_draw(result, only)
    if detector is not None and draw_result is not None:
        try:
            return detector.draw_detections(
                frame,
                draw_result,
                show_labels=True,
                show_confidence=True,
                show_class=True,
                annotator_type="color",
                thickness=2,
                text_scale=0.45,
            )
        except Exception:
            pass

    return _draw_dets_fallback(frame, dets or [], only=only)


def draw_capture(
    frame: np.ndarray,
    cfg: Config,
    *,
    detector: Any = None,
    result: Any = None,
    dets: Optional[Sequence[DetectionDict]] = None,
    highlight: Optional[DetectionDict] = None,
    wp: int = 0,
    try_id: int = 0,
    n: int = 0,
    valid: int = 0,
    chosen_est: str = "",
) -> np.ndarray:
    img = annotate_detections(
        frame, detector=detector, result=result, dets=dets
    )
    draw_aim_cross(img, aim_point(cfg))
    chosen = chosen_est if chosen_est else "—"
    draw_hud(
        img,
        "CAPTURE",
        [f"wp{wp}  try{try_id}  {n}/{valid}", f"chosen {chosen}"],
    )
    return img


def draw_center_p1(
    frame: np.ndarray,
    cfg: Config,
    *,
    detector: Any = None,
    result: Any = None,
    dets: Optional[Sequence[DetectionDict]] = None,
    highlight: Optional[DetectionDict] = None,
    err_x: float = 0.0,
    err_y: float = 0.0,
    vel_x: float = 0.0,
    vel_y: float = 0.0,
    streak: int = 0,
    locked: str = "",
) -> np.ndarray:
    img = annotate_detections(
        frame,
        detector=detector,
        result=result,
        dets=dets,
        only=highlight,
    )
    aim = aim_point(cfg)
    draw_threshold_gate(img, aim, cfg.center_threshold_px)
    if highlight is not None:
        draw_error_arrow(img, highlight["center"], aim)
    draw_aim_cross(img, aim)
    draw_hud(
        img,
        "CENTER p1",
        [
            f"err {err_x:+.0f},{err_y:+.0f}px  gate {cfg.center_threshold_px:.0f}",
            f"v {vel_x:+.2f},{vel_y:+.2f}  streak {streak}/{cfg.center_confirm_frames}",
            f"lock {locked}" if locked else "",
        ],
    )
    return img


def draw_center_p2(
    frame: np.ndarray,
    cfg: Config,
    *,
    detector: Any = None,
    result: Any = None,
    dets: Optional[Sequence[DetectionDict]] = None,
    highlight: Optional[DetectionDict] = None,
    err_x: float = 0.0,
    err_y: float = 0.0,
    vel_x: float = 0.0,
    vel_y: float = 0.0,
    vel_z: float = 0.0,
    lidar: float = 0.0,
    gate_px: float = 0.0,
    locked: str = "",
) -> np.ndarray:
    img = annotate_detections(
        frame,
        detector=detector,
        result=result,
        dets=dets,
        only=highlight,
    )
    aim = aim_point(cfg)
    gate = gate_px if gate_px > 0 else cfg.center_phase2_threshold_px
    draw_threshold_gate(img, aim, gate)
    if highlight is not None:
        draw_error_arrow(img, highlight["center"], aim)
    draw_aim_cross(img, aim)
    draw_altitude_bar(img, lidar, cfg.center_alt)
    draw_hud(
        img,
        "CENTER p2",
        [
            f"{lidar:.2f}->{cfg.center_alt:.2f}m  err {err_x:+.0f},{err_y:+.0f}",
            f"cmd {vel_x:+.2f} {vel_y:+.2f} {vel_z:+.2f}  gate {gate:.0f}",
            f"lock {locked}" if locked else "",
        ],
    )
    return img
