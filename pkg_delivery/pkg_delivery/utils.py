import math

from pkg_delivery import Config

XY = tuple[float, float]


def meters_per_pixel(altitude: float, cfg: Config) -> XY:
    cover_w = 2.0 * altitude * math.tan(math.radians(cfg.camera_fov_h / 2.0))
    cover_h = 2.0 * altitude * math.tan(math.radians(cfg.camera_fov_v / 2.0))
    return cover_w / cfg.camera_width, cover_h / cfg.camera_height


def pixel_to_body(u: float, v: float, altitude: float, cfg: Config) -> XY:
    """Ground point seen at pixel (u, v) -> (forward, left) offset from the drone.

    Image top is the drone nose and image right is the drone right, so a point
    above the image center is ahead (+forward) and a point right of the center
    is to the right (-left).
    """
    mpp_x, mpp_y = meters_per_pixel(altitude, cfg)
    forward = -(v - cfg.camera_height_center) * mpp_y + cfg.camera_offset_y
    left = -(u - cfg.camera_width_center) * mpp_x + cfg.camera_offset_x
    return forward, left
