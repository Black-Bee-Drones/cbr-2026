from __future__ import annotations

from typing import TYPE_CHECKING

from nectar.vision import C920Config, ImageHandler, OpenCVConfig, ROSConfig

if TYPE_CHECKING:
    from interaction.config import Config


def make_camera(cfg: Config) -> ImageHandler:
    """ROS topic (starts with '/'), the back C920, 'webcam[:index]' or a nectar key."""
    if cfg.image_source.startswith("webcam"):
        _, _, index = cfg.image_source.partition(":")
        return ImageHandler(
            "webcam",
            config=OpenCVConfig(name="webcam", device_index=int(index or 0), width=640, height=480),
        )
    if cfg.image_source.startswith("/"):
        return ImageHandler(cfg.image_source, config=ROSConfig(topic=cfg.image_source))
    if cfg.image_source == "c920":
        return ImageHandler("c920", config=C920Config(name="back_camera", profile=0))
    return ImageHandler(cfg.image_source)
