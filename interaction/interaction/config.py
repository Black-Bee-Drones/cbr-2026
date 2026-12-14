from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def package_src_dir(package: str = "interaction") -> Path:
    """Source folder of the package (``<ws>/src/.../interaction``), on any machine.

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
    """Mission parameters.

    Frames:
    * takeoff frame: origin and heading of the FIRST takeoff, x forward,
      y left, yaw CCW (same as mapping_v2). The drone starts on the pad
      looking NORTH, so takeoff-frame -y (right) is EAST.
    * body frame: FLU (x forward, y left, z up), what move_velocity expects.
    * camera frame: +x where the camera looks, +y the camera's left. Gesture
      directions are defined here (see utils/gestures.py).

    Heights: ``*_height`` values are above the takeoff surface (vision pose,
    unaffected by what is underneath); ``*_agl`` values are above whatever is
    underneath (lidar on the real drone).
    """

    # Mission
    bases: int = (
        6  # landing goal shown in the terminal (3 with two drones); never triggers RTL
    )

    # Approach (rules: on a team-computer command the drone approaches the
    # operator at the arena centre). Fixed point, never steered by detections
    # (human tracking is forbidden). Climb first, then slide LEFT over the
    # Phase 4 maze (1.54 m tall): with the left camera the operator at the
    # centre is then right behind the drone, in the camera view.
    approach_left: float = (
        3.0  # m to the RIGHT of the takeoff heading (takeoff frame -y)
    )
    approach_forward: float = 0.0  # m BACKWARDS (takeoff frame -x)
    approach_height: float = 1.7  # m above the takeoff surface
    approach_yaw: float = (
        -90.0
    )  # deg relative to the takeoff heading (0 = keep looking north)
    approach_precision: float = 0.2
    approach_timeout: float = 40.0
    confirm_approach: bool = True  # wait for ENTER ("comando do computador da equipe")

    # Operator recognition (shown in the terminal before gesture control)
    recognize_confirm_frames: int = 10  # consecutive frames with two valid hands
    recognize_timeout: float = 60.0

    # Gesture models (jetson-test/modelos_onnx copied into interaction/models)
    model_dir: str = ""  # empty = <interaction package source>/models
    engine_dir: str = ""  # TensorRT engine cache; empty = model_dir
    classifier: str = "vit"  # "vit" (ViT-Small 224) | "mobilenet" (MobileNetV4 128)
    inference_backend: str = "auto"  # "auto" | "tensorrt" | "onnxruntime"
    fp16: bool = True  # TensorRT engines in FP16 when the TensorRT version supports it
    min_det_conf: float = 0.45  # RF-DETR hand score
    min_cls_conf: float = (
        0.5  # classifier probability; below it the hand counts as unknown
    )
    processing_width: int = 640
    processing_height: int = 480

    # Gesture confirmation (seconds the gesture must be held)
    continuous_hold: float = 0.3
    single_hold: float = 1.0  # land / return: a wrong one costs the attempt
    frame_timeout: float = 0.3  # take_photo timeout; the drone holds meanwhile
    status_log_period: float = 1.0

    # After each landing: stay on the base, then take off again automatically
    ground_time: float = 3.0  # s on the base (touch must be visible to the judge)

    # Gesture velocities (camera frame)
    velocity_vertical: float = 0.2
    velocity_sideways: float = 0.2
    velocity_in_out: float = 0.2
    velocity_yaw: float = 0.3  # rad/s
    min_agl: float = 0.5  # DESCER stops this close to what is underneath
    max_height: float = 2.8  # SUBIR stops here (above the takeoff surface)

    # Takeoff
    takeoff_altitude: float = 1.0
    takeoff_timeout: float = 40.0
    takeoff_max_retries: int = 5
    takeoff_precision: float = 0.2
    confirm_first_takeoff: bool = True  # wait for ENTER before the first takeoff

    # Visualization for the judge: annotated frames published as
    # sensor_msgs/CompressedImage (view with rqt_image_view) and saved to disk.
    # Off in the arena: the judge follows the commands in the terminal, and
    # images over ROS use too much of the (unreliable) Wi-Fi.
    publish_image: bool = False
    image_topic: str = "/interaction/image/compressed"
    publish_every_n: int = 2
    save_debug_frames: bool = True
    saved_frames_dir: str = "~/ros2_ws/interaction_frames"
    debug_every_n: int = 3
    debug_jpeg_quality: int = 80

    # Every photo of the flight, raw + annotated (hand boxes only), and the
    # hand detections as CSV (--save). Not published on ROS.
    save_images: bool = False
    logs_dir: str = str(package_src_dir() / "logs")

    # Drone
    drone_type: str = "mavlink"
    connection_string: str = "udp:127.0.0.1:14551"
    expect_lidar: bool = True
    vision_pose_topic: str = "/visual_slam/tracking/vo_pose_covariance"

    # Camera: C920 facing left (the D435i looks forward for cuVSLAM).
    image_source: str = "c920"
    camera_facing: str = "left"  # "front" | "back" | "left" | "right"

    # --realsense: detect with the D435i RGB instead (looks forward, +x). The
    # realsense node already owns the device for cuVSLAM, so read its topic.
    realsense_topic: str = "/camera/color/image_raw"


def realsense_overrides(cfg: Config) -> dict:
    """--realsense: D435i as the image source, looking forward, no approach yaw."""
    return dict(
        image_source=cfg.realsense_topic, camera_facing="front", approach_yaw=0.0
    )


@dataclass(frozen=True)
class SITLConfig(Config):
    """ArduPilot SITL + Gazebo (simulation/ arena) driven by the laptop webcam.

    Stand in front of the webcam as if it were the drone's left C920:
    ``camera_facing`` stays "left", so FRENTE moves the simulated drone
    towards the (virtual) operator at the arena centre, as on the real drone.
    """

    connection_string: str = "tcp:127.0.0.1:5762"
    expect_lidar: bool = False
    image_source: str = "webcam:0"
    confirm_first_takeoff: bool = False
    confirm_approach: bool = False
    recognize_timeout: float = 120.0
    # Inside src/, so on the SITL container the frames survive on the bind mount.
    saved_frames_dir: str = str(package_src_dir() / "frames")


CONFIG_PROFILES = {
    "default": Config,
    "sitl": SITLConfig,
}
