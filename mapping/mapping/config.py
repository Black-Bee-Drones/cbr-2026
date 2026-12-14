from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def package_src_dir(package: str = "mapping") -> Path:
    """Source folder of the package (``<ws>/src/.../mapping``), on any machine.

    Run from ``src/`` (or through a symlink install) this file sits inside it.
    The venv's setuptools copies the Python files into ``install/``, so then
    the workspace ``src/`` is searched from the package's install prefix.
    """
    here = Path(__file__).resolve().parents[1]
    if (here / "package.xml").is_file():
        return here
    try:
        from ament_index_python.packages import get_package_prefix

        ws = Path(get_package_prefix(package)).resolve().parents[1]
        for pattern in ("{}", "*/{}", "*/*/{}"):
            for path in sorted((ws / "src").glob(pattern.format(package))):
                if (path / "package.xml").is_file():
                    return path
    except Exception:
        pass
    return here



@dataclass(frozen=True)
class Config:
    bases: int = 7

    search_area_width: float = 5.0
    search_area_height: float = 5.0
    grid_spacing: float = 1.25
    grid_start_offset: tuple[float, float] = (-0.75, 0.5)

    controler_p_xy = 0.31
    controler_i_xy = 0.0
    controler_d_xy = 0.0
    controler_output_limits_xy = (-0.44, 0.44)
    controler_integral_limits = (-0.10, 0.10)

    search_alt: float = 2.7
    center_alt: float = 1.4
    altitude_tolerance: float = 0.1
    position_tolerance: float = 0.14
    search_timeout: float = 60.0
    takeoff_altitude: float = 1.9
    takeoff_timeout: float = 40.0
    takeoff_max_retries: int = 5
    takeoff_precision: float = 0.2
    landing_altitude: float = 0.8

    pose_lost_timeout: float = 3.0

    search_speed: float = 0.3  # m/s in lane
    waypoint_tolerance: float = 0.3
    waypoint_timeout_margin: float = 5.0
    resume_precision: float = 0.2
    resume_timeout: float = 20.0
    expect_lidar: bool = True
    lidar_filter: float = 0.25  # max diff between lidar value and vision_z source
    lidar_offset_rate: float = 0.05 #m/s
    lidar_hold_max: float = 4.0 #s

    duplicate_radius: float = 1.2

    model_source: str = str(package_src_dir() / "share" / "models" / "best.pt")
    yolo_conf: float = 0.65
    yolo_imgsz: int = 640

    detect_warmup_frames: int = 1
    detect_confirm_frames: int = 2
    detect_confirm_timeout: float = 5.0

    max_lost_frames: int = 10

    saved_frames_dir = "~/ros2_ws/mapping_frames"

    centering_vel_min: float = 0.1
    centering_vel_max: float = 0.21
    centering_timeout: float = 35.0
    precision_landing_timeout: float = 50.0

    center_threshold_px: float = 70.0
    center_phase2_threshold_px: float = 60.0
    center_threshold: float = 0.2

    center_confirm_frames: int = 3
    center_log_period: float = 0.25
    descend_kp: float = 0.16
    descend_vel_min: float = 0.10
    descend_vel_max: float = 0.30
    land_wait_time: float = 5.0

    # image-y → body-x, -image-x → body-y
    image_to_body_x_sign: float = 1.0
    image_to_body_y_sign: float = 1.0

    pre_center_precision: float = 0.15
    pre_center_timeout: float = 10.0

    save_debug_frames: bool = True
    publish_mission_frames: bool = False
    mission_frame_jpeg_quality: int = 85
    overlay_every_n: int = 1

    drone_type: str = "mavlink"
    connection_string: str = "udp:127.0.0.1:14551"
    expect_lidar: bool = True
    vision_pose_topic: str = "/visual_slam/tracking/vo_pose_covariance"

    image_source: str = "c920"
    camera_width: int = 640
    camera_height: int = 480
    camera_flip: int = 2
    camera_fov_h: float = 70.42
    camera_fov_v: float = 43.3
    image_center_x: float = 320.0
    image_center_y: float = 240.0
    image_offset_x: float = 0.08  # NOTE: Offset from where the camera is


@dataclass(frozen=True)
class SITLConfig(Config):
    """ArduPilot SITL + Gazebo vision."""

    drone_type: str = "mavlink"
    connection_string: str = "tcp:127.0.0.1:5762"
    expect_lidar: bool = False
    vision_pose_topic: str = "/visual_slam/tracking/vo_pose_covariance"
    image_source: str = "/down_camera"
    camera_width: int = 640
    camera_height: int = 480
    image_center_x: float = 320.0
    image_center_y: float = 240.0
    image_offset_y: float = 0.0
    camera_fov_h: float = 87.0
    camera_fov_v: float = 58.0

    centering_p_gain: float = 0.0012
    centering_vel_min: float = 0.04
    centering_vel_max: float = 0.38
    center_threshold_px: float = 24.0
    # Keep ≤ Phase1 residual so XY still corrects while descending.
    center_phase2_threshold_px: float = 16.0
    center_confirm_frames: int = 5
    descend_kp: float = 0.35
    descend_vel_min: float = 0.12
    descend_vel_max: float = 0.35
    pre_center_precision: float = 0.20
    pre_center_timeout: float = 20.0
    image_to_body_x_sign: float = -1.0
    center_alt: float = 1.2
    # Lighter I/O while SITL + Gazebo already stress the laptop.
    overlay_every_n: int = 2
    mission_frame_jpeg_quality: int = 70


CONFIG_PROFILES = {
    "default": Config,
    "sitl": SITLConfig,
}
