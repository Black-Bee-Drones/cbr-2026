"""Per-flight record of the FIND_PACKAGE / PICKUP_PACKAGE / DELIVER_PACKAGE frames.

Enabled with --log_detections 1. Layout (one folder per state entry):

<detections_dir>/<flight start>/
    01_find_package/
        raw-*.jpg        every camera frame the state used
        det-*.jpg        frames with a detection: YOLO boxes + controller overlay
        telemetry.csv    one row per frame: pose, detection, errors, commands
        pid_plot.png     written when the state ends (python3 -m
                         pkg_delivery.detection_log.plot <csv> to redo it)
    02_pickup_package/
    03_deliver_package/
    04_find_package/ ...
"""

from __future__ import annotations

import csv
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Optional, Sequence

import numpy as np
from yasmin import YASMIN_LOG_INFO, YASMIN_LOG_WARN

from pkg_delivery.detection_log.frame_saver import FrameSaver
from pkg_delivery.detection_log.overlay import draw_overlay
from pkg_delivery.detection_log.plot import plot_segment

FIELDS = [
    "t",  # s since the state started
    "stamp",  # unix time
    "frame",  # raw-*.jpg file of this row ("" if the saver dropped it)
    "det_frame",  # det-*.jpg file with the overlay, if any
    "state",
    "pose_x",  # takeoff frame, m
    "pose_y",
    "pose_z",
    "pose_yaw_deg",
    "height",  # above the target surface, m (approach only)
    "n_det",  # detections of the active class in the frame
    "detected",  # 1 if a detection drove this row (tracked target / search hit)
    "conf",
    "target_x",  # tracked target, takeoff frame, m
    "target_y",
    "px_u",  # target center in the image, px
    "px_v",
    "err_px_x",  # px_u - image center (right +)
    "err_px_y",  # px_v - image center (down +)
    "err_fwd_m",  # target offset from the drone, body forward +
    "err_left_m",  # body left +
    "err_m",  # horizontal distance
    "yaw_err_deg",  # package OBB yaw error (pickup with alignment)
    "vx",  # commands sent to move_velocity (body FLU, m/s, rad/s)
    "vy",
    "vz",
    "vyaw",
    "centered",  # consecutive centered frames (approach)
    "descending",  # approach
    "streak",  # consecutive confirming frames (search)
    "lane_dx",  # remaining lane error (search)
    "error",  # vision callback exception for this frame, if any
]


def _fmt(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


class DetectionLogger:
    def __init__(
        self,
        root: str | Path,
        center_tolerance: float = 0.0,
        vel_limit: float = 0.44,
        jpeg_quality: int = 85,
    ) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.flight_dir = Path(root).expanduser().resolve() / stamp
        self.flight_dir.mkdir(parents=True, exist_ok=True)
        self._tolerance = center_tolerance
        self._vel_limit = vel_limit
        self._saver = FrameSaver(self.flight_dir, jpeg_quality=jpeg_quality)
        self._saver.start()
        self._lock = threading.Lock()
        self._segment = 0
        self._folder: Optional[str] = None
        self._state = ""
        self._t0 = 0.0
        self._file: Optional[IO[str]] = None
        self._writer: Optional[csv.DictWriter] = None
        self._plots: list[threading.Thread] = []
        self._closed = False
        YASMIN_LOG_INFO(f"[DETECTION LOG] saving to {self.flight_dir}")

    # -- segments ------------------------------------------------------------
    def start(self, state: str) -> None:
        """Open a new folder + CSV for one entry into `state`."""
        with self._lock:
            self._end_locked()
            self._segment += 1
            self._state = state
            self._folder = f"{self._segment:02d}_{state}"
            path = self.flight_dir / self._folder / "telemetry.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("w", newline="")
            self._writer = csv.DictWriter(self._file, fieldnames=FIELDS, restval="")
            self._writer.writeheader()
            self._t0 = time.monotonic()

    def end(self) -> None:
        with self._lock:
            self._end_locked()

    def _end_locked(self) -> None:
        if self._file is None:
            return
        path = Path(self._file.name)
        self._file.close()
        self._file = self._writer = None
        self._folder = None
        thread = threading.Thread(target=self._plot, args=(path,), daemon=True)
        thread.start()
        self._plots.append(thread)

    # -- rows ----------------------------------------------------------------
    def log(
        self,
        row: dict[str, Any],
        raw: Optional[np.ndarray] = None,
        annotated: Optional[np.ndarray] = None,
        target_px: Optional[tuple[float, float]] = None,
        lines: Sequence[str] = (),
    ) -> None:
        """One row per frame. `raw` is always saved; `annotated` (the YOLO
        frame) gets the controller overlay and is saved as det-*.jpg."""
        with self._lock:
            if self._writer is None or self._folder is None:
                return
            name = self._saver.save(self._folder, "raw", raw)
            if annotated is not None:
                h, w = annotated.shape[:2]
                center = (w / 2.0, h / 2.0)
                if target_px is not None:
                    row.setdefault("px_u", target_px[0])
                    row.setdefault("px_v", target_px[1])
                    row.setdefault("err_px_x", target_px[0] - center[0])
                    row.setdefault("err_px_y", target_px[1] - center[1])
                cmd = None
                if row.get("vx") is not None and row.get("vy") is not None:
                    cmd = (row["vx"], row["vy"])
                image = draw_overlay(
                    annotated, [f"{self._state}", *lines], center, target_px, cmd,
                    self._vel_limit,
                )
                row["det_frame"] = self._saver.save(self._folder, "det", image)
            now = time.time()
            self._writer.writerow(
                {
                    "t": f"{time.monotonic() - self._t0:.3f}",
                    "stamp": f"{now:.3f}",
                    "frame": name or "",
                    "state": self._state,
                    **{k: _fmt(v) for k, v in row.items() if k in FIELDS},
                }
            )
            self._file.flush()

    # -- plots / shutdown ----------------------------------------------------
    def _plot(self, csv_path: Path) -> None:
        try:
            out = plot_segment(csv_path, tolerance=self._tolerance)
            if out is not None:
                YASMIN_LOG_INFO(f"[DETECTION LOG] plot saved to {out}")
        except Exception as e:
            YASMIN_LOG_WARN(f"[DETECTION LOG] plot failed for {csv_path}: {e}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.end()
        for thread in self._plots:
            thread.join(timeout=15.0)
        self._saver.stop()
        if self._saver.dropped:
            YASMIN_LOG_WARN(f"[DETECTION LOG] {self._saver.dropped} images dropped (disk too slow)")
        YASMIN_LOG_INFO(f"[DETECTION LOG] closed {self.flight_dir}")
