"""Mission parameters for Phase 2 (package delivery).

Frames used everywhere in this package:
* takeoff frame: origin and heading of the FIRST takeoff (on the 0.5 m pad),
  x forward (towards the wall), y left (towards the Phase 4 maze), z up.
* body frame: FLU (x forward, y left, z up), what move_velocity expects.
* image: u to the right, v down; image top = drone nose.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

# Delivery base positions in the takeoff frame (meters). The rules give them in
# advance; fill these in at the arena. Z is the base surface height relative to
# the takeoff frame (floor = -0.5 because the takeoff pad is 0.5 m high).
BASE_1 = (-4.2, 0.0, 0.0)
BASE_2 = (-3.2, 1.3, 0.0)
BASE_3 = (-3.2, 1.3, 0.0)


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

    # --- Stepper
    stepper_pins: tuple[int, ...] = 11, 13, 15, 16
    stepper_open: float = 360.0
    stepper_close: float = 0.0
    stepper_steps_per_revolution: int = 4096  # half-steps, 28BYJ-48 gearbox
    stepper_rpm: float = 10.0  # output shaft; 1 rpm made a 360 deg move take 60 s
    # Limit switch pin (same numbering as stepper_pins); None = no homing, the
    # power-on position is 0 deg, so power the gripper up closed.
    stepper_home_pin: int | None = None

    # --- Detector
    ai_model_source: str = "/home/jetson/ros2_ws/src/cbr-2026/pkg_delivery/pkg_delivery/ai_model/model_obb_nano.pt"
    yolo_conf: float = 0.65
    # Min YOLO confidence for the delivery-base cross (DELIVER approach). Lower
    # than yolo_conf: with 0.65 some runs saw no cross at all and went to RTL.
    # Tune from a --log_detections 1 flight (conf column, det-*.jpg).
    cross_conf: float = 0.4
    # Image boxes (x1, y1, x2, y2 in camera_width x camera_height pixels) where
    # the drone sees its own legs; detections centered inside are dropped. Find
    # them in a --log_detections 1 flight (det-*.jpg).
    self_mask_px: tuple[tuple[int, int, int, int], ...] = ()
    base_class_name: str = "base"
    pkg_class_name: str = "package"
    cross_class_name: str = "cross"

    # --- Takeoff (TAKEOFF state)
    takeoff_height: float = 1.5
    confirm_takeoff: bool = True  # wait for ENTER before the first takeoff
    # After takeoff: BODY move (x back, y left), then turn in place.
    takeoff_offset_x: float = -1.0
    takeoff_offset_y: float = 1.0
    map_yaw_deg: float = -90.0  # nectar yaw: degrees, CCW positive -> 90 deg clockwise
    # Re-takeoff after landing on a base: altitude above that base.
    retakeoff_height: float = 1.0
    retakeoff_timeout: float = (
        15.0  # s, nectar settle wait (see navigation.common.retakeoff)
    )
    takeoff_max_retries: int = 5

    # --- FIND_PACKAGE (continuous lane search, from mapping_v2)
    map_altitude: float = 1.5  # takeoff frame
    # Lane along takeoff +y (body backwards after the yaw), from y=takeoff_offset_y.
    map_lane_length: float = 4.0
    map_speed: float = 0.3
    map_waypoint_tolerance: float = 0.2
    map_lane_timeout_margin: float = 25.0  # s added to length / speed
    pose_lost_timeout: float = 2.0
    search_conf: float = 0.65  # min YOLO confidence for a search hit (>= yolo_conf)
    # Search hits must lie within this distance of the lane (takeoff x = 0).
    # The 2 m-wide maze roof spans takeoff x in [-1.25, 0.75]; in Gazebo the
    # drone's own legs were detected as packages at x ~ 1.3.
    search_corridor_half_width: float = 1.25
    detect_confirm_frames: int = 3
    detect_confirm_radius: float = 0.5  # same package between consecutive frames
    duplicate_radius: float = 1.0  # closer than this to a handled package -> ignore
    # Kits sit on the Phase 4 roof: 1.5 m above the floor, the takeoff pad is
    # 0.5 m high, so the roof is 1.0 m above the takeoff frame.
    map_package_surface_height_m: float | None = 1.0
    resume_precision: float = 0.15
    resume_timeout: float = 40.0

    # --- PICKUP_PACKAGE / DELIVER_PACKAGE (visual servo, from mapping_v2)
    approach_kp: float = 0.41
    approach_ki: float = 0.0
    approach_kd: float = 0.0
    approach_vel_max: float = 0.44
    approach_integral_limit: float = 0.10
    lock_radius: float = 0.8  # first match: max distance from the search estimate
    track_radius: float = 0.3  # then: max jump of the tracked target between frames
    center_tolerance: float = 0.15  # m, horizontal error to start descending
    descend_tolerance: float = 0.05  # m, horizontal error allowed while descending
    descend_speed: float = 0.2
    landing_altitude: float = 0.4  # above the target surface; below it, drone.land()
    center_confirm_frames: int = 3
    lost_timeout: float = 2.0  # target not seen for this long after the first match
    # Before the first match: time to acquire the target once the approach
    # starts (drone still settling after move_to, slow first YOLO frames).
    acquire_timeout: float = 8.0
    approach_timeout: float = 60.0
    yaw_kp: float = 0.8
    yaw_rate_max: float = 0.3  # rad/s
    pickup_yaw_tolerance_deg: float = 3.0  # package long axis vs drone axis
    # Ignore the OBB angle when long/short side < this (kit is 19.5 x 13 cm,
    # 1.5); near-square boxes swap their long side between frames.
    pickup_min_aspect: float = 1.3
    # Align the drone with the package long axis before descending.
    pickup_align_yaw: bool = True
    # Sign of the yaw command from the OBB angle error. +1.0 from geometry:
    # cv2 angles grow clockwise in the image (y down) and a CCW drone yaw
    # turns the scene clockwise in a down camera with image top = nose. Not
    # verified in flight: flip if the drone turns away from the package axis.
    pickup_yaw_sign: float = 1.0
    # Height above the target: "vision" = pose z - target z (works over the
    # roof in SITL), "lidar" = downward rangefinder.
    surface_alt_source: Literal["vision", "lidar"] = "lidar"
    gripper_wait_time: float = 1.0

    # --- Delivery
    arena_package_count: int = 3
    packages_to_deliver: int = 3
    base_1: tuple[float, float, float] = BASE_1
    base_2: tuple[float, float, float] = BASE_2
    base_3: tuple[float, float, float] = BASE_3
    delivery_base_side_m: float = 1.0

    # --- DELIVER_PACKAGE blind drop (navigation/blind_drop.py, --blind-drop)
    # True: skip the cross servo (camera blocked by the carried package) and
    # descend on the lidar over the configured base position instead.
    blind_drop: bool = False
    # Lidar reading (m) at which the gripper opens, hovering over the base.
    blind_drop_altitude: float = 0.5
    blind_drop_xy_tolerance: float = 0.25  # m from the base center to keep descending
    blind_drop_timeout: float = 40.0

    pkg_catch_servo_aux_out: int = 1  # Aux output channel for the catch servo.
    pkg_catch_servo_pwm: int = 1500  # PWM value to close the gripper.
    pkg_drop_servo_pwm: int = 1000  # PWM value to release; calibrate for the gripper.

    # --- Detection log (--log_detections 1): every FIND/PICKUP/DELIVER frame,
    # detection frames with the controller overlay and a CSV per state entry.
    # See pkg_delivery/detection_log/detection_logger.py.
    log_detections: int = 0
    detections_dir: str = "/home/jetson/ros2_ws/src/cbr-2026/pkg_delivery/detections"

    # --- RTL
    rtl_height: float = 2.0  # transit altitude, above the maze roof
    # Home cross position in the takeoff frame (meters); Z is the cross surface.
    rtl_target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Landing offset from the cross in drone axes (meters): (+) forward/left.
    rtl_offset_forward: float = -0.20
    rtl_offset_left: float = 0.0

    def __post_init__(self) -> None:
        """Validate fixed camera geometry and mapping tolerances once."""
        if not all(
            isfinite(size) and size > 0
            for size in (self.camera_width, self.camera_height)
        ):
            raise ValueError("Invalid camera resolution.")
        if not all(
            isfinite(fov) and 0 < fov < 180
            for fov in (self.camera_fov_h, self.camera_fov_v)
        ):
            raise ValueError("Camera fields of view must be between 0 and 180 degrees.")
        if not all(
            isfinite(offset) for offset in (self.camera_offset_x, self.camera_offset_y)
        ):
            raise ValueError("Camera offsets must be finite.")
        if self.map_package_surface_height_m is not None and not isfinite(
            self.map_package_surface_height_m
        ):
            raise ValueError("Mapping surface height must be finite or None.")
        if (
            self.delivery_base_side_m is None
            or not isfinite(self.delivery_base_side_m)
            or self.delivery_base_side_m <= 0
        ):
            raise ValueError("Delivery base dimensions must be positive meters.")
        if type(
            self.packages_to_deliver
        ) is not int or not 1 <= self.packages_to_deliver <= min(
            self.arena_package_count, len(self.delivery_bases)
        ):
            raise ValueError(
                "Packages to deliver must be between 1 and the available packages/bases."
            )
        if (
            type(self.pkg_catch_servo_aux_out) is not int
            or self.pkg_catch_servo_aux_out < 0
            or self.pkg_catch_servo_pwm <= 0
            or self.pkg_drop_servo_pwm <= 0
        ):
            raise ValueError("Invalid gripper servo parameters.")
        if not 0 < self.cross_conf <= 1:
            raise ValueError("cross_conf must be in (0, 1].")
        if self.acquire_timeout <= 0 or self.lost_timeout <= 0:
            raise ValueError("acquire_timeout and lost_timeout must be positive.")
        if not isfinite(self.stepper_rpm) or self.stepper_rpm <= 0:
            raise ValueError("stepper_rpm must be finite and positive.")
        if (
            not 0 < self.blind_drop_altitude < self.map_altitude
            or self.blind_drop_xy_tolerance <= 0
            or self.blind_drop_timeout <= 0
        ):
            raise ValueError("Invalid blind drop parameters.")

    @property
    def delivery_bases(self) -> list[tuple[float, float, float]]:
        return [self.base_1, self.base_2, self.base_3]


@dataclass
class SITLConfig(Config):
    """ArduPilot SITL + Gazebo (pkg_delivery/launch/sitl_gazebo.launch.py)."""

    connection_string: str = "tcp:127.0.0.1:5762"
    expect_lidar: bool = False
    image_source: str = "/down_camera"
    camera_fov_h: float = 87.0
    camera_fov_v: float = 58.0
    ai_model_source: str = "/home/ros2_ws/src/cbr-2026/pkg_delivery/pkg_delivery/ai_model/model_obb_nano.pt"
    # The synthetic Gazebo kit (plain red box) scores 0.6-0.7 from 2 m above the
    # roof but drops to ~0.2 from 1.1 m, so the real 0.65 threshold loses it
    # mid-descent. The approach tracks down to 0.1; the search needs 0.5 (0.1
    # confirmed a false package at the wall). Revisit once the sim kit has a
    # real-photo texture.
    yolo_conf: float = 0.1
    cross_conf: float = 0.1
    search_conf: float = 0.5
    # YOLO's OBB on the synthetic kit is near-square (aspect ~1.05 vs 1.5 for
    # the real kit) and its angle is noise, so yaw alignment can't converge.
    pickup_align_yaw: bool = False
    # YOLO loses the synthetic kit below ~0.6 m above it (conf < 0.1), so the
    # real 0.4 m never triggers land() in Gazebo.
    landing_altitude: float = 0.7
    # Gazebo drone leg, top-left of /down_camera: YOLO calls it "package" at
    # up to 0.54 from 3 m (190 logged frames: centers in x 40-240, y 80-200).
    self_mask_px: tuple[tuple[int, int, int, int], ...] = ((20, 60, 260, 220),)
    confirm_takeoff: bool = False
    # The sim roof is 1.0 m above the takeoff frame; at the real-test 1.5 m the
    # kit fills the frame from 0.5 m and YOLO doesn't detect it.
    map_altitude: float = 3.0
    # Under the bind-mounted src/ so the log survives the container.
    detections_dir: str = "/home/ros2_ws/src/cbr-2026/pkg_delivery/detections"
    center_tolerance: float = 0.10
    center_confirm_frames: int = 5
    # Gazebo delivery bases (gen_phase2_arena.py), world (wx, wy, wz) converted
    # to the takeoff frame (pad at (-3, -3.25), facing -y): x = -3.25 - wy,
    # y = wx + 3, z = wz - 0.5.
    base_1: tuple[float, float, float] = (-4.20, 2.1, 0.0)  # world (0.0, 0.5) floor
    base_2: tuple[float, float, float] = (-5.25, 0.5, -0.5)  # world (-2.5, 2.0) floor
    base_3: tuple[float, float, float] = (
        -2.25,
        6.0,
        0.51,
    )  # world (3.0, -1.0) pedestal


@dataclass(frozen=True)
class LaunchCommands:
    """Shell commands that launch/task2.launch.py runs (same as the manual terminals).

    Every field is the default of the launch argument with the same name, so any of
    them can still be overridden with ``ros2 launch ... <field>:=<value>``.
    """

    # --- Isaac ROS container (terminal 1)
    # Brings the container up when none is running. It is `docker run -it --rm`, so
    # the launch holds its session open on a pseudo-TTY and the container is removed
    # when the launch stops.
    isaac_activate: str = "isaac-ros activate"
    isaac_container: str = ""  # empty = first running container named *isaac_ros*
    docker_user: str = "admin"
    vslam_cmd: str = (
        "ros2 launch isaac_ros_visual_slam isaac_ros_visual_slam_realsense.launch.py"
    )
    vslam_kill_pattern: str = "isaac_ros_visual_slam_realsense"  # pkill -f on shutdown

    # --- Vision pose bridge to the Pixhawk (terminal 2); aliases are resolved
    vp_cmd: str = "vp"

    # --- Mission (terminal 3); `--config <profile>` is appended
    task_cmd: str = "ros2 run pkg_delivery mangalarga"
    task_config: str = "default"
    mission_delay: float = 15.0  # s after VSLAM/vp start, so the EKF has vision


CONFIG_PROFILES = {
    "default": Config,
    "sitl": SITLConfig,
}
