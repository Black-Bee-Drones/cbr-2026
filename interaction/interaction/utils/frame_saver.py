"""Non-blocking JPEG saver for debug frames.

Usage:
    saver = FrameSaver("~/ros2_ws/interaction_frames", every_n=3)
    saver.start()
    saver.save("gesture", "raw", frame)           # never blocks the control loop
    saver.stop()                                   # flushes pending frames
"""
from __future__ import annotations

import os
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import yasmin


class FrameSaver:
    def __init__(
        self,
        root: str | os.PathLike,
        every_n: int = 1,
        jpeg_quality: int = 85,
        max_queue: int = 30,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.every_n = max(1, every_n)
        self.jpeg_quality = jpeg_quality

        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._count = 0  # frames seen by due()
        self._seq = 0    # images queued, keeps filenames unique

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._stop_evt.clear()
        self._count = 0
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        yasmin.YASMIN_LOG_INFO(f"FrameSaver saving to {self.root}")

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)  # lets the worker flush the queue
            self._thread = None

    # -- API ---------------------------------------------------------------
    def due(self) -> bool:
        """Call once per control-loop frame; True on every `every_n`-th call.

        Lets you skip the (expensive) overlay drawing on frames you won't save,
        and keeps raw/annotated images in sync.
        """
        self._count += 1
        return self._count % self.every_n == 0

    def save(self, folder: str, stem: str, image: Optional[np.ndarray]) -> bool:
        """Queue an image; returns False if it was dropped."""
        if image is None or self._thread is None:
            return False
        self._seq += 1
        path = self.root / folder / f"{stem}-{time.time():.3f}-{self._seq:05d}.jpg"
        try:
            self._queue.put_nowait((path, image.copy()))
            return True
        except queue.Full:
            return False  # drop the frame, never block the control loop

    # -- worker ------------------------------------------------------------
    def _worker(self) -> None:
        params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        while not (self._stop_evt.is_set() and self._queue.empty()):
            try:
                path, img = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), img, params):
                    yasmin.YASMIN_LOG_WARN(f"FrameSaver: imwrite failed for {path}")
            except Exception as e:
                yasmin.YASMIN_LOG_WARN(f"FrameSaver: failed to save {path}: {e}")
