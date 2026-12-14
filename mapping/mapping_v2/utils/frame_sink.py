"""JPEG disk sink + optional ROS publish. No in-mission MP4 (use frames_to_video)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CompressedImage

MISSION_FRAME_TOPIC = "/mapping_v2/mission/image/compressed"
DEFAULT_SAVE_ROOT = Path.home() / "cbr2026"


class FramePublisher:
    """Publish annotated frames as ``sensor_msgs/CompressedImage``."""

    def __init__(
        self,
        node: Node,
        topic: str = MISSION_FRAME_TOPIC,
        jpeg_quality: int = 85,
        frame_id: str = "down_camera",
    ) -> None:
        self._node = node
        self._jpeg_quality = int(jpeg_quality)
        self._frame_id = frame_id
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._pub = node.create_publisher(CompressedImage, topic, qos)
        self._topic = topic

    @property
    def topic(self) -> str:
        return self._topic

    def has_subscribers(self) -> bool:
        return self._pub.get_subscription_count() > 0

    def publish(self, frame: np.ndarray) -> None:
        if frame is None or not self.has_subscribers():
            return
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        )
        if not ok:
            return
        msg = CompressedImage()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        msg.format = "jpeg"
        msg.data = buf.tobytes()
        self._pub.publish(msg)


class FrameSink:
    """Per-stage JPEG sink (+ optional live publish)."""

    def __init__(
        self,
        *,
        prefix: str,
        save_root: Optional[Path] = None,
        publisher: Optional[FramePublisher] = None,
        jpeg_quality: int = 85,
    ) -> None:
        self._prefix = prefix
        self._publisher = publisher
        self._jpeg_quality = int(jpeg_quality)
        self._counter = 0
        if save_root is not None:
            self._save_dir: Optional[Path] = Path(save_root) / prefix
            self._save_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._save_dir = None

    @property
    def save_dir(self) -> Optional[Path]:
        return self._save_dir

    @property
    def prefix(self) -> str:
        return self._prefix

    def emit(self, frame: Optional[np.ndarray]) -> None:
        if frame is None:
            return
        self._counter += 1
        if self._save_dir is not None:
            path = self._save_dir / f"{self._prefix}_{self._counter:04d}.jpg"
            cv2.imwrite(
                str(path),
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
            )
        if self._publisher is not None:
            self._publisher.publish(frame)


def init_mission_recorder(
    cfg: Any,
    node: Optional[Node] = None,
) -> dict:
    """Create run root + optional publisher; returns blackboard fields."""
    out: dict = {
        "debug_root": None,
        "frame_publisher": None,
        "overlay_counter": 0,
        "frame_sinks": {},
    }
    save = bool(getattr(cfg, "save_debug_frames", True))
    publish = bool(getattr(cfg, "publish_mission_frames", False))
    if not (save or publish):
        return out

    if save:
        root = DEFAULT_SAVE_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
        root.mkdir(parents=True, exist_ok=True)
        out["debug_root"] = root

    jpeg_q = int(getattr(cfg, "mission_frame_jpeg_quality", 85))
    if publish and node is not None:
        out["frame_publisher"] = FramePublisher(node, jpeg_quality=jpeg_q)
    return out


def close_mission_recorder(blackboard: Any) -> None:
    """No-op reserved for future cleanup (publisher is owned by the node)."""
    if "frame_publisher" in blackboard:
        blackboard["frame_publisher"] = None


def build_stage_sink(blackboard: Any, stage: str) -> Optional[FrameSink]:
    cfg = blackboard["config"] if "config" in blackboard else None
    session = blackboard["debug_session"] if "debug_session" in blackboard else None
    publisher = (
        blackboard["frame_publisher"] if "frame_publisher" in blackboard else None
    )
    jpeg_q = 85
    if cfg is not None:
        jpeg_q = int(getattr(cfg, "mission_frame_jpeg_quality", 85))
        if not getattr(cfg, "save_debug_frames", True):
            session = None
        if not getattr(cfg, "publish_mission_frames", False):
            publisher = None

    if session is None and publisher is None:
        return None
    return FrameSink(
        prefix=stage,
        save_root=Path(session) if session is not None else None,
        publisher=publisher,
        jpeg_quality=jpeg_q,
    )


def get_or_create_sink(blackboard: Any, stage: str) -> Optional[FrameSink]:
    sinks: Dict[str, FrameSink]
    if "frame_sinks" in blackboard and blackboard["frame_sinks"] is not None:
        sinks = blackboard["frame_sinks"]
    else:
        sinks = {}
        blackboard["frame_sinks"] = sinks

    session = blackboard["debug_session"] if "debug_session" in blackboard else None
    key = f"{session}/{stage}" if session is not None else stage
    sink = sinks.get(key)
    if sink is None:
        sink = build_stage_sink(blackboard, stage)
        if sink is not None:
            sinks[key] = sink
            blackboard["frame_sinks"] = sinks
    return sink
