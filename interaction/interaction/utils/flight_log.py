"""Every photo taken during a flight, raw and annotated, plus the hand detections.

logs/
    raw/<flight start>/
        <photo timestamp>.jpg     camera frame as captured
        detections.csv            one row per hand, see FIELDS
    annotated/<flight start>/
        <photo timestamp>.jpg     same frame with the hand boxes and pose classes

Nothing is published on ROS (the judge follows the commands in the terminal).
Boxes are stored in the captured frame's pixels, so they match raw/ and annotated/.
The queue is unbounded: the control loop only writes a CSV row, the JPEG
encoding runs in a worker thread.
"""
from __future__ import annotations

import csv
import os
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import IO, Optional

import cv2
import numpy as np
import yasmin

from interaction.utils.recognizer import GestureReading

FIELDS = [
    "photo",  # file name, the same in raw/ and annotated/
    "side",  # "esq" / "dir": image side
    "pose",  # classifier class, "?" below the confidence threshold
    "pose_conf",
    "det_conf",  # hand detector score
    "x1", "y1", "x2", "y2",  # hand box, pixels of the captured frame
    "cx", "cy", "width", "height",  # box centre and size, pixels
    "img_w", "img_h",  # captured frame size, to normalise the box for YOLO
]

_BACKLOG_WARN = 100  # pending images before a warning is logged
_GREEN = (88, 205, 54)
_ORANGE = (0, 165, 255)
_GREY = (160, 160, 160)


class FlightLog:
    def __init__(self, root: str | os.PathLike, jpeg_quality: int = 85) -> None:
        flight = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base = Path(root).expanduser().resolve()
        self.raw_dir = base / "raw" / flight
        self.annotated_dir = base / "annotated" / flight
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.annotated_dir.mkdir(parents=True, exist_ok=True)

        self._params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._photos = 0
        self._file: IO[str] = (self.raw_dir / "detections.csv").open("w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()
        self._thread.start()
        yasmin.YASMIN_LOG_INFO(f"FlightLog: saving to {base}")

    def record(self, frame: np.ndarray, reading: Optional[GestureReading] = None) -> None:
        """Saves one captured frame. `reading` is the recognizer output for it, if any."""
        photo = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S.%f')}.jpg"
        h, w = frame.shape[:2]
        hands = reading.hands if reading is not None else []

        # Boxes come from the processed (resized) image; map them to the captured frame.
        ph, pw = (reading.image.shape[:2] if reading is not None and reading.image is not None
                  else (h, w))
        sx, sy = w / pw, h / ph
        boxes = [
            tuple(round(v) for v in (x1 * sx, y1 * sy, x2 * sx, y2 * sy))
            for x1, y1, x2, y2 in (hand.box for hand in hands)
        ]

        self._photos += 1
        self._queue.put((self.raw_dir / photo, frame.copy()))
        if hands:
            annotated = _draw(frame.copy(), hands, boxes)
        else:
            annotated = frame.copy()
        self._queue.put((self.annotated_dir / photo, annotated))
        if self._queue.qsize() > _BACKLOG_WARN:
            yasmin.YASMIN_LOG_WARN(
                f"FlightLog: {self._queue.qsize()} images waiting to be written"
            )

        for hand, (x1, y1, x2, y2) in zip(hands, boxes):
            self._writer.writerow({
                "photo": photo,
                "side": hand.side,
                "pose": hand.pose,
                "pose_conf": f"{hand.pose_conf:.4f}",
                "det_conf": f"{hand.det_conf:.4f}",
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cx": f"{(x1 + x2) / 2:.1f}", "cy": f"{(y1 + y2) / 2:.1f}",
                "width": x2 - x1, "height": y2 - y1,
                "img_w": w, "img_h": h,
            })
        if hands:
            self._file.flush()

    @property
    def photo_count(self) -> int:
        return self._photos

    def close(self, timeout: float = 60.0) -> None:
        """Waits for the queued images to be written, then closes the CSV."""
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            yasmin.YASMIN_LOG_WARN(
                f"FlightLog: {self._queue.qsize()} images still pending after {timeout:.0f}s"
            )
        self._file.close()
        yasmin.YASMIN_LOG_INFO(f"FlightLog: {self._photos} photos in {self.raw_dir.parent}")

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            path, img = item
            try:
                if not cv2.imwrite(str(path), img, self._params):
                    yasmin.YASMIN_LOG_WARN(f"FlightLog: imwrite failed for {path}")
            except Exception as e:
                yasmin.YASMIN_LOG_WARN(f"FlightLog: failed to save {path}: {e}")


def _draw(image: np.ndarray, hands, boxes) -> np.ndarray:
    """Hand boxes with the pose class only: no panel, no telemetry."""
    for hand, (x1, y1, x2, y2) in zip(hands, boxes):
        color = _GREEN if hand.side == "esq" else _ORANGE
        if not hand.valid:
            color = _GREY
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        cv2.putText(
            image, hand.pose, (x1 + 2, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
        )
    return image
