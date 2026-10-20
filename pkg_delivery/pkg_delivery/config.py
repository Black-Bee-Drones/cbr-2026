from dataclasses import dataclass
from typing import Literal
from math import radians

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
    # Yanked from IMAV repo - C920e replacing IMX
    # camera_down_source: str = "opencv"
    # camera_down_topic: str = "/down_camera"
    # camera_down_is_compressed: bool = True
    # camera_down_offset_x: float = 0.11
    # camera_down_offset_y: float = 0.0
    # camera_down_hfov: float = radians(86)
    # camera_down_vfov: float = radians(47)
    # camera_down_width: int = 640
    # camera_down_height: int = 640
    # camera_down_image_center_x: float = 320.0
    # camera_down_image_center_y: float = 320.0

    image_source: str = "C920"

    camera_width: int = 640
    camera_width_center: int = camera_width // 2
    camera_width_offset: int = 0

    camera_height: int = 480
    camera_height_center: int = camera_height // 2
    camera_height_offset: int = 0

    camera_fov_h: float = 70.42
    camera_fov_v: float = 43.30

    # --- Detector
    yolo_imgsz: int = 640
    # Landing bases
    base_model_source: str = "yolo26n.pt"
    base_yolo_conf: float = 0.65
    # Package
    # returns a angle (radians) in [-π/4, 3π/4)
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

    precision_rtl_output_vz: float = -0.2
    precision_rtl_lost_tolerance: int = 5

    # --- Recognition
    roof_x: float = 0.0
    roof_y: float = 0.0

    map_packages_min_dets_to_confirm: int = 3

    # --- Delivery Coordinates
    # TODO: argsparse to dynamicaly set delivery_coords trough CLI
    delivery_coords: list[tuple[float, float]] = [
        (0.0, 0.0), # First base
        (0.0, 0.0), # Second base
        (0.0, 0.0)  # Third base
    ]

    # --- Timeouts (seconds)
    precision_rtl_timeout: float = 300.0
    map_packages_detection_timeout: float = 1.0
    pkg_centering_timeout: float = 30.0
    pkg_descend_timeout: float = 10.0

    # --- Packages Constants - Detect Packages
    controller_pkg_yaw_kp: float = 0.00069
    controller_pkg_p_xy: float = 0.1067
    controller_pkg_i_xy: float = 0.0
    controller_pkg_d_xy: float = 0.0
    pkg_output_limits: tuple[float, float] = (-0.17, 0.17) # captain's number

    pkg_detect_warmup_frames: int = 2

    pkg_rejection_radius_max: float = 0.35  # Max radius (in meters) to accept a "valid" pkg detection

    pkg_center_threshold_px: float = 70.0
    pkg_center_threshold: float = 0.18
    pkg_center_yaw_tolerance_deg: float = 3.0   # degrees tolerance to consider the longitudinal axis aligned with the 19.5 cm face of the pkg

    pkg_center_required_frames: int = 3

    pkg_descend_step: float = 0.20  # Fixed descent step after alignment, in meters.
    pkg_descend_speed: float = 0.20  # Vertical speed while descending, in meters per second.
    pkg_land_height: float = 0.10  # Start landing below this lidar height, in meters.
    pkg_descend_precision: float = 0.02  # Stop margin for each descent step, in meters.
    pkg_grab_height_tolerance: float = 0.05  # Tolerance for lidar height to consider it "zero" for the grab action.

    pkg_catch_servo_aux_out: int = 1  # Aux output channel for the catch servo.
    pkg_catch_servo_pwm: int = 1500  # PWM value to actuate the catch servo.
    pkg_drop_height: float = 0.0  # Lidar height for releasing the package; zero is allowed.
    pkg_drop_height_tolerance: float = 0.05  # Allowed margin above the drop height, in meters.
    pkg_drop_servo_pwm: int = 1000  # PWM value to release the package; calibrate for the gripper.

    # descend_kp: float = 0.16
    # descend_vel_min: float = 0.10
    # descend_vel_max: float = 0.30
    # land_wait_time: float = 5.0

    # --- Thresholds
    precision_rtl_center_threshold_xy_sqrd: float = 0.0324
    delivery_base_align_threshold_x: float = 50.0
    delivery_base_align_threshold_y: float = 50.0

    # --- PID
    # PrecisionRTL
    precision_rtl_pidx_kp: float = 0.1065
    precision_rtl_pidx_kd: float = 0.0
    precision_rtl_pidx_ki: float = 0.0
    precision_rtl_pidx_setpoint: float = 0.0
    precision_rtl_pidx_output_limits: tuple[float, float] = (-1.0, 1.0)
    precision_rtl_pidx_integral_limits: tuple[float, float] = (-1.0, 1.0)
    precision_rtl_pidx_output_deadband: float = 0.0

    precision_rtl_pidy_kp: float = 0.1065
    precision_rtl_pidy_kd: float = 0.0
    precision_rtl_pidy_ki: float = 0.0
    precision_rtl_pidy_setpoint: float = 0.0
    precision_rtl_pidy_output_limits: tuple[float, float] = (-1.0, 1.0)
    precision_rtl_pidy_integral_limits: tuple[float, float] = (-1.0, 1.0)
    precision_rtl_pidy_output_deadband: float = 0.0

    precision_rtl_pidw_kp: float = 0.0
    precision_rtl_pidw_kd: float = 0.0
    precision_rtl_pidw_ki: float = 0.0
    precision_rtl_pidw_setpoint: float = 0.0
    precision_rtl_pidw_output_limits: tuple[float, float] = (-1.0, 1.0)
    precision_rtl_pidw_integral_limits: tuple[float, float] = (-1.0, 1.0)
    precision_rtl_pidw_output_deadband: float = 0.0

