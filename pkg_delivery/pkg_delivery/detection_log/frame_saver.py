"""Non-blocking JPEG writer (copy of mapping_v2 utils/frame_saver.py)."""

from __future__ import annotations

import os
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from yasmin import YASMIN_LOG_WARN


class FrameSaver:
    def __init__(
        self, root: str | os.PathLike, jpeg_quality: int = 85, max_queue: int = 300
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.jpeg_quality = jpeg_quality
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seq = 0  # keeps file names unique and in order
        self.dropped = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)  # lets the worker flush the queue
            self._thread = None

    def save(self, folder: str, stem: str, image: Optional[np.ndarray]) -> Optional[str]:
        """Queue an image without blocking; returns its file name, None if dropped."""
        if image is None or self._thread is None:
            return None
        self._seq += 1
        name = f"{stem}-{self._seq:06d}-{time.time():.3f}.jpg"
        try:
            self._queue.put_nowait((self.root / folder / name, image.copy()))
            return name
        except queue.Full:
            self.dropped += 1
            return None  # never block the control loop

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
                    YASMIN_LOG_WARN(f"FrameSaver: imwrite failed for {path}")
            except Exception as e:
                YASMIN_LOG_WARN(f"FrameSaver: failed to save {path}: {e}")
