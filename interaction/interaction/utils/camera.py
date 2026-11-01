from __future__ import annotations

from typing import TYPE_CHECKING

from nectar.vision import C920Config, ImageHandler, ROSConfig

if TYPE_CHECKING:
    from interaction.config import Config


def make_camera(cfg: Config) -> ImageHandler:
    """ROS topic (starts with '/'), the back C920, or any nectar camera key."""
    if cfg.image_source.startswith("/"):
        return ImageHandler(cfg.image_source, config=ROSConfig(topic=cfg.image_source))
    if cfg.image_source == "c920":
        return ImageHandler("c920", config=C920Config(name="back_camera", profile=0))
    return ImageHandler(cfg.image_source)
