from dataclasses import dataclass
from typing import Literal

from pkg_delivery.states.recognition import map_packages

@dataclass
class Config():
    # --- Drone
    drone_type: Literal["mavlink", "mavros"] = "mavlink"
    connection_string: str = "udp:127.0.0.1:14551"
    battery_connection_string: str = "udp:127.0.0.1:1455x"
    expect_lidar: bool = True
    vision_pose_topic: str = "/visual_slam/tracking/vo_pose_covariance"

    # --- Camera
    image_source: str = "imx219"
    camera_width: int = 1640
    camera_height: int = 1232
    camera_flip: int = 2
    camera_fov_h: float = 62.2
    camera_fov_v: float = 48.8
    image_center_x: float = 820.0
    image_center_y: float = 616.0
    image_offset_y: float = 189.0

    # --- Detector
    yolo_imgsz: int = 640
    # Landing bases
    base_model_source: str = "yolo26n.pt"
    base_yolo_conf: float = 0.65
    # Package
    pkg_model_source: str = "yolo26n-obb.pt"
    pkg_yolo_conf: float = 0.65

    # --- PID
    pid_kp: float = 0.0
    pid_ki: float = 0.0
    pid_kd: float = 0.0

    # --- Core
    takeoff_height: float = 3.0
    rtl_height: float = 3.0
    max_altitude: float = 5.0 # TODO: rever, n sei se é isso memo

    # --- Recognition
    roof_x: float = 0.0
    roof_y: float = 0.0

    map_packages_min_dets_to_confirm: int = 3

    # --- Delivery Coordinates
    delivery_coords: list[tuple[float, float]] = [
        (0.0, 0.0), # First base
        (0.0, 0.0), # Second base
        (0.0, 0.0)  # Third base
    ]

    # --- Timeouts (seconds)
    map_packages_detection_timeout: float = 1.0

