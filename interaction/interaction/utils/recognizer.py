"""Frame -> two hands with poses -> gesture (RF-DETR + classifier pipeline)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional

import cv2
import numpy as np

from interaction.utils.gestures import BACKGROUND, Gesture, build_table, classify

if TYPE_CHECKING:
    from interaction.config import Config


@dataclass(frozen=True)
class HandReading:
    side: str  # "esq" / "dir": IMAGE side (esq = operator's right hand when facing the camera)
    pose: str  # classifier class, or "?" below the confidence threshold
    pose_conf: float
    det_conf: float
    box: tuple[int, int, int, int]  # xyxy in the processed image

    @property
    def center_px(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0)

    @property
    def valid(self) -> bool:
        return self.pose not in ("?", BACKGROUND)


@dataclass
class GestureReading:
    gesture: Gesture
    hands: list[HandReading] = field(default_factory=list)  # image-left first
    image: Optional[np.ndarray] = None  # the processed (resized) frame
    timings: dict[str, float] = field(default_factory=dict)  # ms

    @property
    def valid_hands(self) -> int:
        return sum(1 for h in self.hands if h.valid)

    def describe(self) -> str:
        """One line for the terminal: poses, confidences and image position."""
        if not self.hands:
            return "nenhuma mao"
        return " | ".join(
            f"{h.side}:{h.pose} {h.pose_conf:.2f} "
            f"({h.center_px[0]:.0f},{h.center_px[1]:.0f})px det {h.det_conf:.2f}"
            for h in self.hands
        )


class GestureRecognizer:
    """Runs the hand pipeline on a frame and classifies the two-hand gesture."""

    def __init__(self, cfg: Config, log: Callable[[str], None] = print) -> None:
        # Lazy: importing torch/TensorRT is slow and unnecessary for unit tests.
        from interaction.utils.hand_models import HandPipeline

        self.cfg = cfg
        self.pipeline = HandPipeline(
            model_dir=cfg.model_dir,
            classifier=cfg.classifier,
            backend=cfg.inference_backend,
            fp16=cfg.fp16,
            det_conf=cfg.min_det_conf,
            engine_dir=cfg.engine_dir,
            log=log,
        )
        self.table = build_table(self.pipeline.gestos)

    def start(self) -> None:
        self.pipeline.load()

    def close(self) -> None:
        pass

    def process(self, frame: np.ndarray) -> GestureReading:
        cfg = self.cfg
        image = frame
        if image.shape[1] != cfg.processing_width or image.shape[0] != cfg.processing_height:
            image = cv2.resize(image, (cfg.processing_width, cfg.processing_height))

        detections = self.pipeline(image)
        hands = []
        for det, side in zip(detections, _sides(len(detections))):
            pose = det.pose if det.pose_conf >= cfg.min_cls_conf else "?"
            hands.append(
                HandReading(
                    side=side,
                    pose=pose,
                    pose_conf=det.pose_conf,
                    det_conf=det.score,
                    box=tuple(int(round(v)) for v in det.box),  # type: ignore[arg-type]
                )
            )

        reading = GestureReading(Gesture.NADA, hands, image, dict(self.pipeline.timings))
        if len(hands) == 2 and all(h.valid for h in hands):
            reading.gesture = classify(self.table, hands[0].pose, hands[1].pose)
        return reading


def _sides(n: int) -> list[str]:
    # The pipeline returns hands sorted image-left first. A single hand has no side.
    return ["esq", "dir"] if n == 2 else ["?"] * n
