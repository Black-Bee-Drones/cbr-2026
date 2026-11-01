from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Mission parameters.

    Frames:
    * takeoff frame: origin and heading of the FIRST takeoff, x forward,
      y left, yaw CCW (same as mapping_v2).
    * body frame: FLU (x forward, y left, z up), what move_velocity expects.
    * camera frame: +x where the camera looks, +y the camera's left. Gesture
      directions are defined here (see utils/gestures.py).
    """

    # Mission
    bases: int = 6  # landings before the automatic RTL (3 when flying two drones)

    # Operator (arena centre, red X). Takeoff-frame position, measured with the
    # SITL arena layout: takeoff pad at world (-3.0, -3.25) facing -Y (south),
    # centre at world (0, 0) -> 3.25 m behind and 3.0 m to the left.
    # TODO: confirm in the real arena (depends on the takeoff heading).
    operator_x: float = -3.25
    operator_y: float = 3.0
    operator_standoff: float = 1.5  # m kept from the operator, on the takeoff side
    operator_altitude: float = 1.5  # hands roughly at camera height
    approach_precision: float = 0.2
    approach_timeout: float = 40.0
    confirm_approach: bool = True  # wait for ENTER ("comando do computador da equipe")

    # Operator recognition (shown in the terminal before gesture control)
    recognize_min_hands: int = 2
    recognize_confirm_frames: int = 10
    recognize_timeout: float = 60.0

    # Hand tracking (nectar HandTracker / MediaPipe)
    hand_model_path: str = ""  # empty = nectar downloads hand_landmarker.task
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.6
    min_tracking_confidence: float = 0.6
    processing_width: int = 640
    processing_height: int = 480
    # MediaPipe labels hands as if the image were mirrored. True for a normal
    # camera looking at the operator (same as cvzone flipType=True in 2025).
    swap_handedness: bool = True

    # Gesture confirmation (seconds the gesture must be held)
    continuous_hold: float = 0.3
    single_hold: float = 1.0  # land / takeoff: a wrong one ends the attempt
    min_ground_time: float = 2.0  # s on a base before takeoff is accepted
    frame_timeout: float = 0.3  # take_photo timeout; the drone holds meanwhile
    status_log_period: float = 1.0

    # Gesture velocities (camera frame)
    velocity_vertical: float = 0.2
    velocity_sideways: float = 0.2
    velocity_in_out: float = 0.2
    velocity_yaw: float = 0.1  # rad/s
    min_altitude: float = 0.6  # DESCER is ignored below this
    max_altitude: float = 2.5  # SUBIR is ignored above this

    # Takeoff
    takeoff_altitude: float = 1.5
    takeoff_timeout: float = 40.0
    takeoff_max_retries: int = 5
    takeoff_precision: float = 0.2
    confirm_first_takeoff: bool = True  # wait for ENTER before the first takeoff

    # Return to launch
    rtl_altitude: float = 1.5

    # Visualization for the judge: annotated frames published as
    # sensor_msgs/CompressedImage (view with rqt_image_view) and saved to disk.
    publish_image: bool = True
    image_topic: str = "/interaction/image/compressed"
    publish_every_n: int = 2
    save_debug_frames: bool = True
    saved_frames_dir: str = "~/ros2_ws/interaction_frames"
    debug_every_n: int = 3
    debug_jpeg_quality: int = 80

    # Drone
    drone_type: str = "mavlink"
    connection_string: str = "udp:127.0.0.1:14551"
    expect_lidar: bool = True
    vision_pose_topic: str = "/visual_slam/tracking/vo_pose_covariance"

    # Camera: C920 facing backwards so the operator does not disturb cuVSLAM.
    image_source: str = "c920"
    camera_facing: str = "back"  # "front" | "back"


@dataclass(frozen=True)
class SITLConfig(Config):
    """ArduPilot SITL + Gazebo (mapping_v2 arena).

    Gazebo has no operator, so recognition times out and the drone returns
    home. To try gestures against the simulated drone use a real webcam:
    ``camera:=webcam camera_facing:=front``.
    """

    connection_string: str = "tcp:127.0.0.1:5762"
    expect_lidar: bool = False
    image_source: str = "/front_camera/image"
    camera_facing: str = "front"
    confirm_first_takeoff: bool = False
    confirm_approach: bool = False
    recognize_timeout: float = 20.0


CONFIG_PROFILES = {
    "default": Config,
    "sitl": SITLConfig,
}
