from dataclasses import dataclass
from math import isfinite
from typing import Literal


# Delivery base coordinates in the takeoff frame (meters).
BASE_1_X = 0.0
BASE_1_Y = 0.0
BASE_2_X = 0.0
BASE_2_Y = 0.0
BASE_3_X = 0.0
BASE_3_Y = 0.0


@dataclass
class Config:
    # --- Drone
    drone_type: Literal["mavlink", "mavros"] = "mavlink"
    connection_string: str = "udp:127.0.0.1:14551"
    expect_lidar: bool = True
    vision_pose_topic: str = "/visual_slam/tracking/vo_pose_covariance"

    image_source: str = "C920"

    # --- Camera
    camera_width: int = 640
    camera_width_center: float = camera_width / 2
    camera_width_offset: int = 0

    camera_height: int = 480
    camera_height_center: float = camera_height / 2
    camera_height_offset: int = 0

    camera_fov_h: float = 70.42
    camera_fov_v: float = 43.30
    camera_offset_x: float = 0.0  # meters forward of the drone center
    camera_offset_y: float = 0.0  # meters left of the drone center

    # --- Detector
    ai_model_source: str = "/home/jetson/ros2_ws/src/pkg_delivery/pkg_delivery/pkg_delivery/ai_model/model_obb_nano.pt"
    yolo_conf: float = 0.65
    base_class_name: str = "base"
    pkg_class_name: str = "package"
    cross_class_name: str = "cross"

    # --- Core
    takeoff_height: float = 1.5
    rtl_height: float = 2.0
    max_altitude: float = 4.0

    precision_rtl_output_vz: float = -0.2
    precision_rtl_lost_tolerance: int = 5

    land_altitude: float = 0.0

    # --- Recognition
    roof_step_back_x: float = 0.0
    roof_x: float = 0.0
    roof_y: float = -3.0
    map_altitude: float = 3.0

    map_bases_min_dets_to_confirm: int = 3
    map_bases_detection_timeout: float = 30.0
    arena_base_count: int = 3
    base_1_x: float = BASE_1_X
    base_1_y: float = BASE_1_Y
    base_2_x: float = BASE_2_X
    base_2_y: float = BASE_2_Y
    base_3_x: float = BASE_3_X
    base_3_y: float = BASE_3_Y
    map_package_surface_height_m: float | None = 1.5

    delivery_base_side_m: float = 1.0

    map_match_distance_m: float = 0.35  # maximum 3D (x, y, z) deviation per target
    map_takeoff_distance_tolerance_m: float = 0.25  # maximum radial variation
    map_match_ambiguity_m: float = 0.05  # minimum assignment cost difference

    # --- Catch Align
    catch_align_descend_vz = 0.2

    # --- Timeouts (seconds)
    precision_rtl_timeout: float = 300.0
    map_packages_detection_timeout: float = 30.0
    pkg_centering_timeout: float = 30.0
    pkg_descend_timeout: float = 10.0

    # --- Packages Constants - Detect Packages
    pkg_output_limits: tuple[float, float] = (-0.41, 0.41)

    pkg_rejection_radius_max: float = (
        0.35  # Max radius (in meters) to accept a "valid" pkg detection
    )

    pkg_center_threshold_px: float = 70.0
    pkg_center_threshold: float = 0.18
    pkg_center_yaw_tolerance_deg: float = 3.0  # degrees tolerance to consider the longitudinal axis aligned with the 19.5 cm face of the pkg

    pkg_center_required_frames: int = 3

    pkg_descend_step: float = 0.20  # Fixed descent step after alignment, in meters.
    pkg_descend_speed: float = (
        0.20  # Vertical speed while descending, in meters per second.
    )
    pkg_descend_precision: float = 0.02  # Stop margin for each descent step, in meters.
    pkg_grab_height_tolerance: float = (
        0.75  # Tolerance for lidar height to consider it "zero" for the grab action.
    )

    pkg_catch_servo_aux_out: int = 1  # Aux output channel for the catch servo.
    pkg_catch_servo_pwm: int = 1500  # PWM value to actuate the catch servo.
    pkg_drop_height: float = (
        0.0  # Lidar height for releasing the package; zero is allowed.
    )
    pkg_drop_height_tolerance: float = (
        0.05  # Allowed margin above the drop height, in meters.
    )
    pkg_drop_servo_pwm: int = (
        1000  # PWM value to release the package; calibrate for the gripper.
    )

    # --- Thresholds
    precision_rtl_center_threshold_xy_sqrd: float = 0.0324
    delivery_base_align_threshold_xy: float = 50.0

    catch_align_threshold_xy = 0.2

    # --- PID
    # PrecisionRTL
    precision_rtl_pidxy_kp: float = 0.1065
    precision_rtl_pidxy_kd: float = 0.0
    precision_rtl_pidxy_ki: float = 0.0

    # Catch Align
    align_pidxy_kp: float = 0.0069
    align_pidxy_ki: float = 0.405
    align_pidxy_kd: float = 0.0

    align_pidw_kp: float = 0.0
    align_pidw_ki: float = 0.0
    align_pidw_kd: float = 0.0

    def __post_init__(self) -> None:
        """Validate fixed camera geometry and mapping tolerances once."""
        if not all(
            isfinite(size) and size > 0
            for size in (
                self.camera_width,
                self.camera_height,
            )
        ):
            raise ValueError("Invalid camera resolution.")
        if not all(
            isfinite(fov) and 0 < fov < 180
            for fov in (
                self.camera_fov_h,
                self.camera_fov_v,
            )
        ):
            raise ValueError("Camera fields of view must be between 0 and 180 degrees.")
        if not all(
            isfinite(offset)
            for offset in (
                self.camera_offset_x,
                self.camera_offset_y,
            )
        ):
            raise ValueError("Camera offsets must be finite.")
        if self.map_package_surface_height_m is not None and not isfinite(
            self.map_package_surface_height_m
        ):
            raise ValueError("Mapping surface height must be finite or None.")

        if (
            self.delivery_base_side_m is not None
            or not isfinite(self.delivery_base_side_m)
            or self.delivery_base_side_m <= 0
        ):
            raise ValueError("Delivery base dimensions must be positive meters.")

        if not all(
            isfinite(value) and value > 0
            for value in (
                self.map_match_distance_m,
                self.map_takeoff_distance_tolerance_m,
                self.map_match_ambiguity_m,
            )
        ):
            raise ValueError("Mapping tolerances must be finite and positive.")
