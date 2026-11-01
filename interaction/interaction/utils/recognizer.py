"""nectar HandTracker -> per-frame gesture reading."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import cv2
import numpy as np

from interaction.utils.gestures import (
    LEFT,
    RIGHT,
    Fingers,
    Gesture,
    assign_sides,
    classify,
    fingers_up,
)

if TYPE_CHECKING:
    from interaction.config import Config


@dataclass(frozen=True)
class HandReading:
    side: str  # operator's real hand: "Right" / "Left"
    fingers: Fingers
    confidence: float
    center_px: tuple[float, float]  # in the processed image
    landmarks_px: tuple[tuple[int, int], ...]


@dataclass
class GestureReading:
    gesture: Gesture
    hands: list[HandReading] = field(default_factory=list)
    image: Optional[np.ndarray] = None  # the processed (resized) frame

    def hand(self, side: str) -> Optional[HandReading]:
        # Highest confidence if MediaPipe labels both hands the same.
        same = [h for h in self.hands if h.side == side]
        return max(same, key=lambda h: h.confidence) if same else None

    @property
    def right(self) -> Optional[HandReading]:
        return self.hand(RIGHT)

    @property
    def left(self) -> Optional[HandReading]:
        return self.hand(LEFT)

    def describe(self) -> str:
        """One line for the terminal: hands, fingers and image position."""
        if not self.hands:
            return "nenhuma mao"
        parts = []
        for h in sorted(self.hands, key=lambda h: h.side, reverse=True):
            fingers = "".join(str(f) for f in h.fingers)
            parts.append(
                f"{'D' if h.side == RIGHT else 'E'}[{fingers}] "
                f"({h.center_px[0]:.0f},{h.center_px[1]:.0f})px {h.confidence:.2f}"
            )
        return " | ".join(parts)


class GestureRecognizer:
    """Runs MediaPipe on a frame and classifies the two-hand gesture."""

    def __init__(self, cfg: Config) -> None:
        # Lazy: importing nectar.vision.HandTracker pulls MediaPipe/TFLite.
        from nectar.vision import HandTracker, HandTrackerConfig

        self.cfg = cfg
        self._tracker = HandTracker(
            HandTrackerConfig(
                model_path=cfg.hand_model_path or None,
                num_hands=2,
                min_detection_confidence=cfg.min_detection_confidence,
                min_presence_confidence=cfg.min_presence_confidence,
                min_tracking_confidence=cfg.min_tracking_confidence,
                running_mode="IMAGE",
            )
        )

    def start(self) -> None:
        self._tracker.start()
        # Warm-up so the first real frame is not slow.
        self.process(
            np.zeros((self.cfg.processing_height, self.cfg.processing_width, 3), dtype=np.uint8)
        )

    def close(self) -> None:
        self._tracker.close()

    def process(self, frame: np.ndarray) -> GestureReading:
        cfg = self.cfg
        image = frame
        if image.shape[1] != cfg.processing_width or image.shape[0] != cfg.processing_height:
            image = cv2.resize(image, (cfg.processing_width, cfg.processing_height))
        h, w = image.shape[:2]

        self._tracker.detect(image)
        raw = self._tracker.get_hands()
        points = [tuple((int(lm.x * w), int(lm.y * h)) for lm in hand.landmarks) for hand in raw]
        centers = [
            (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            for pts in points
        ]
        sides = assign_sides(
            [hand.handedness for hand in raw], [c[0] for c in centers], cfg.swap_handedness
        )
        hands = [
            HandReading(
                side=side,
                fingers=fingers_up(hand.landmarks, side),
                confidence=float(hand.confidence),
                center_px=center,
                landmarks_px=pts,
            )
            for hand, side, center, pts in zip(raw, sides, centers, points)
        ]

        reading = GestureReading(Gesture.NADA, hands, image)
        if len(hands) == 2:
            right, left = reading.right, reading.left
            reading.gesture = classify(
                right.fingers if right else None, left.fingers if left else None
            )
        return reading
