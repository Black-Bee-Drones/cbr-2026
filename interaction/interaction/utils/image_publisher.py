"""Publishes annotated frames as JPEG so the judge can watch (rqt_image_view)."""
from __future__ import annotations

import cv2
import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage


class ImagePublisher:
    def __init__(
        self, node: Node, topic: str, every_n: int = 1, jpeg_quality: int = 80
    ) -> None:
        self._node = node
        self._pub = node.create_publisher(CompressedImage, topic, qos_profile_sensor_data)
        self._every_n = max(1, every_n)
        self._params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        self._count = 0

    def due(self) -> bool:
        """Call once per frame; True on every ``every_n``-th call."""
        self._count += 1
        return self._count % self._every_n == 0

    def publish(self, image: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", image, self._params)
        if not ok:
            return
        msg = CompressedImage()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = "interaction_camera"
        msg.format = "jpeg"
        msg.data = buf.tobytes()
        self._pub.publish(msg)

    def close(self) -> None:
        try:
            self._node.destroy_publisher(self._pub)
        except Exception:
            pass
