"""Helpers shared by the states."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import yasmin
from nectar.control import AltitudeSource
from nectar.control.vehicle.drone import VehicleDrone
from nectar.control.vehicle.types import LocalTarget
from yasmin import Blackboard

from interaction.config import Config
from interaction.utils.frame_saver import FrameSaver
from interaction.utils.geometry import world_to_takeoff
from interaction.utils.image_publisher import ImagePublisher
from interaction.utils.overlay import annotate
from interaction.utils.recognizer import GestureReading

_BOLD_BLUE = "\033[1;34m"
_BOLD_GREEN = "\033[1;32m"
_BOLD_YELLOW = "\033[1;33m"
_RESET = "\033[0;0m"


def bb_get(blackboard: Blackboard, key: str, default: Any = None) -> Any:
    try:
        return blackboard.get(key)
    except Exception:
        return default


def altitude_source(cfg: Config) -> AltitudeSource:
    return AltitudeSource.LIDAR if cfg.expect_lidar else AltitudeSource.AUTO


def read_altitude(drone: VehicleDrone, cfg: Config) -> Optional[float]:
    """Above what is underneath (lidar on the real drone)."""
    return drone.get_altitude(altitude_source(cfg))


def read_height(drone: VehicleDrone, home: Optional[LocalTarget]) -> Optional[float]:
    """Above the first takeoff spot (vision pose), unaffected by the maze roof.

    Same reference as ``move_to(z=..., reference=TAKEOFF)`` once home is restored.
    """
    z = drone.get_altitude(AltitudeSource.VISION)
    if z is None or home is None:
        return z
    return z - home.position.z


def fmt_alt(value: Optional[float]) -> str:
    return f"{value:.2f}" if value is not None else "--"


def hold(drone: VehicleDrone) -> None:
    drone.move_velocity(0.0, 0.0, 0.0, 0.0)


def takeoff_xy(drone: VehicleDrone, home: Optional[LocalTarget]) -> Optional[tuple[float, float]]:
    """Current vision position in the takeoff frame, None if unavailable."""
    pose = drone.position
    if home is None or pose is None or not hasattr(pose, "position"):
        return None
    return world_to_takeoff(
        pose.position.x, pose.position.y, home.position.x, home.position.y, home.yaw
    )


def takeoff_keeping_home(drone: VehicleDrone, cfg: Config, home: LocalTarget) -> bool:
    """Takes off and restores the FIRST takeoff as the reference frame.

    nectar's takeoff() re-stamps the takeoff position at the current spot
    (and uses it for the altitude adjustment), so home is restored after
    every takeoff, never before. Same trick as mapping_v2.
    """
    ok = drone.takeoff(
        altitude=cfg.takeoff_altitude,
        max_retries=cfg.takeoff_max_retries,
        timeout=cfg.takeoff_timeout,
        precision=cfg.takeoff_precision,
    )
    if not ok:
        return False
    hold(drone)
    drone.set_takeoff_position(home)
    return True


def announce(text: str) -> None:
    """Highlighted line for the judge (commands, recognition, landings)."""
    yasmin.YASMIN_LOG_INFO(f"{_BOLD_GREEN}>>> {text}{_RESET}")


def announce_info(text: str) -> None:
    yasmin.YASMIN_LOG_INFO(f"{_BOLD_BLUE}{text}{_RESET}")


def announce_warn(text: str) -> None:
    yasmin.YASMIN_LOG_WARN(f"{_BOLD_YELLOW}{text}{_RESET}")


def show(
    blackboard: Blackboard,
    folder: str,
    reading: GestureReading,
    lines: Sequence[str],
    progress: float = 0.0,
) -> Optional[np.ndarray]:
    """Publishes and/or saves the annotated frame when either is due."""
    publisher: Optional[ImagePublisher] = bb_get(blackboard, "image_publisher")
    saver: Optional[FrameSaver] = bb_get(blackboard, "frame_saver")
    publish = publisher is not None and publisher.due()
    save = saver is not None and saver.due()
    if not (publish or save) or reading.image is None:
        return None
    image = annotate(reading, lines, progress)
    if publish:
        publisher.publish(image)
    if save:
        saver.save(folder, "annotated", image)
    return image
