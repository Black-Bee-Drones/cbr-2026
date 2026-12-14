"""Annotated JPEGs / live feed / MP4 under ~/cbr2026/<run>/…"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from mapping_v2.config import Config
from mapping_v2.custom_types import DetectionDict
from mapping_v2.utils.frame_sink import DEFAULT_SAVE_ROOT, get_or_create_sink
from mapping_v2.utils.overlay import draw_capture, draw_center_p1, draw_center_p2


def init_debug_root(cfg: Config) -> Optional[Path]:
    if not cfg.save_debug_frames:
        return None
    root = DEFAULT_SAVE_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    return root


def make_debug_session(
    root: Optional[Path], wp_index: int, try_id: int
) -> Optional[Path]:
    if root is None:
        return None
    session = Path(root) / f"wp{int(wp_index):02d}" / f"try{int(try_id):02d}"
    session.mkdir(parents=True, exist_ok=True)
    return session


def emit_stage(
    blackboard: Any,
    stage: str,
    frame: Optional[np.ndarray],
    dets: Sequence[DetectionDict],
    cfg: Config,
    *,
    highlight: Optional[DetectionDict] = None,
    result: Any = None,
    throttle: bool = False,
    **hud_fields: Any,
) -> None:
    if frame is None:
        return

    if throttle:
        every_n = max(1, int(getattr(cfg, "overlay_every_n", 1)))
        n = (
            blackboard["overlay_counter"] + 1
            if "overlay_counter" in blackboard
            else 1
        )
        blackboard["overlay_counter"] = n
        if n % every_n != 0:
            return

    detector = blackboard["detector"] if "detector" in blackboard else None
    stage_l = stage.lower()
    common = dict(
        detector=detector,
        result=result,
        dets=dets,
        highlight=highlight,
    )

    if stage_l == "capture":
        annotated = draw_capture(
            frame,
            cfg,
            **common,
            wp=int(hud_fields.get("wp", 0)),
            try_id=int(hud_fields.get("try_id", hud_fields.get("try", 0))),
            n=int(hud_fields.get("n", len(dets))),
            valid=int(hud_fields.get("valid", 0)),
            chosen_est=str(
                hud_fields.get("chosen_est", hud_fields.get("chosen", ""))
            ),
        )
    elif stage_l in ("center_p1", "center1", "p1"):
        annotated = draw_center_p1(
            frame,
            cfg,
            **common,
            err_x=float(hud_fields.get("err_x", 0.0)),
            err_y=float(hud_fields.get("err_y", 0.0)),
            vel_x=float(hud_fields.get("vel_x", 0.0)),
            vel_y=float(hud_fields.get("vel_y", 0.0)),
            streak=int(hud_fields.get("streak", 0)),
            locked=str(hud_fields.get("locked", "")),
        )
    elif stage_l in ("center_p2", "center2", "p2"):
        annotated = draw_center_p2(
            frame,
            cfg,
            **common,
            err_x=float(hud_fields.get("err_x", 0.0)),
            err_y=float(hud_fields.get("err_y", 0.0)),
            vel_x=float(hud_fields.get("vel_x", 0.0)),
            vel_y=float(hud_fields.get("vel_y", 0.0)),
            vel_z=float(hud_fields.get("vel_z", 0.0)),
            lidar=float(hud_fields.get("lidar", 0.0)),
            gate_px=float(hud_fields.get("gate_px", 0.0)),
            locked=str(hud_fields.get("locked", "")),
        )
    else:
        annotated = draw_capture(frame, cfg, **common)

    sink = get_or_create_sink(blackboard, stage)
    if sink is not None:
        sink.emit(annotated)
