from dataclasses import dataclass
from typing import Literal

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
    land_model_source: str = ""
    land_yolo_conf: float = 0.65
    # Package
    pkg_model_source: str = ""
    pkg_yolo_conf: float = 0.65

    # --- PID
    pid_kp: float = 0.0
    pid_ki: float = 0.0
    pid_kd: float = 0.0

    # --- Core States
    takeoff_height: float = 3.0
    rtl_height: float = 3.0

    # --- Go to Phase 4 Roof State
    roof_x: float = 0.0
    roof_y: float = 0.0

    # --- Delivery Coordinates
    delivery_coords: list[tuple[float, float]] = [
        (0.0, 0.0), # First base
        (0.0, 0.0), # Second base
        (0.0, 0.0)  # Third base
    ]
