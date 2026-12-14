import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor
from traceback import format_exc

import numpy as np
from nectar.ai import Detector
from nectar.control import (
    DroneFactory,
    MavlinkConfig,
    MavrosConfig,
    PoseSource,
    VehicleDrone,
)
from nectar.vision.camera.factory import C920Config, ROSConfig
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.battery_telemetry import VoltageMonitor
from pkg_delivery.config import Config
from pkg_delivery.detection_log import DetectionLogger
from pkg_delivery.navigation.common import bb_get
from pkg_delivery.utils import detect_takeoff_objects

# TODO: fazer o cálculo de quanto cada estado gastou de bateria, é manerinho


class Initialize(State):
    """
    Subsystem initialization state for the Yasmin state machine.

    Loads the computer vision models (YOLO) in parallel through a
    ThreadPoolExecutor, creates the drone interface, the camera handler and
    the battery telemetry, and (with log_detections) the detection logger.

    Parameters
    ----------
    config : Config
        Instance holding the global mission and vehicle configuration.

    Attributes
    ----------
    config : Config
        System configuration provided to the constructor.
    blackboard : Optional[Blackboard]
        Yasmin Blackboard instance used to share data between states.
    """

    def __init__(self, config: Config):
        """
        Initialize the `Initialize` state.

        Parameters
        config : Config
        ----------
            Global system configuration.
        """
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])
        self.config: Config = config
        self.blackboard: Blackboard
        self._last_vision_error: tuple[str, float] = ("", 0.0)

    def execute(self, blackboard: Blackboard) -> str:
        try:
            # First, so END can still reach the drone and the servo settings
            # if INIT aborts halfway.
            blackboard.set("config", self.config)
            drone = self._make_drone()
            blackboard.set("drone", drone)
            camera = self._make_camera(self._vision_callback)
            YASMIN_LOG_INFO(
                f"{camera.camera} ready, callback: {camera.image_processing_callback}"
            )
            blackboard.set("camera", camera)

            # Open now so the first PICKUP lands with the gripper ready to grab.
            if not drone.do_servo(
                aux_out=self.config.pwm_aux_out,
                pwm_value=self.config.pwm_value_open,
            ):
                YASMIN_LOG_ERROR("[SERVO] Servo did not open")
                return ABORT

            drone.delay(self.config.gripper_wait_time)

            if not drone.do_servo(
                self.config.pwm_aux_out,
                self.config.pwm_value_neutral,
            ):
                YASMIN_LOG_ERROR("[SERVO] Servo neutral failed")
                return ABORT

            # Load both models in parallel to reduce startup time.
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut_model = pool.submit(
                    self._load_detector,
                    "model",
                    self.config.ai_model_source,
                    self.config.yolo_conf,
                    self.config.ai_device,
                )

                self.blackboard = blackboard
                blackboard.set("detection_logger", None)
                if self.config.log_detections:
                    logger = DetectionLogger(
                        self.config.detections_dir,
                        center_tolerance=self.config.center_tolerance,
                        vel_limit=self.config.approach_vel_max,
                    )
                    blackboard.set("detection_logger", logger)
                    # RTL and END call this on the way out.
                    blackboard.set("stop_debug_handler", logger.close)

                self.ai_detector = fut_model.result()

                blackboard.set("config", self.config)

                blackboard.set("active_detector", "none")
                # Attach the unified processing callback to the camera.

                blackboard.set("battery", VoltageMonitor())

                # Store the models on the blackboard for other states.
                blackboard.set("ai_detector", self.ai_detector)

                blackboard.set("target_package", None)
                blackboard.set("handled_packages", [])
                blackboard.set("resume_point", None)
                blackboard.set("carrying", False)
                blackboard.set("active_surface_height", None)
                # Delivery bases are known in advance (rules): straight from config.
                blackboard.set("mapped_bases", list(self.config.delivery_bases))
                blackboard.set("used_bases", [])

            camera.open()
            if camera.take_photo(wait_for_new=True):
                YASMIN_LOG_INFO("Camera ready")
            else:
                YASMIN_LOG_WARN("Camera take_photo failed")
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            logger = getattr(self, "blackboard", None) and bb_get(
                self.blackboard, "detection_logger"
            )
            if logger is not None:
                logger.close()
            return ABORT

    def _make_drone(self) -> VehicleDrone:
        match self.config.drone_type:
            case "mavlink":
                drone_config = MavlinkConfig(
                    pose_source=PoseSource.VISION,
                    connection_string=self.config.connection_string,
                    expect_lidar=self.config.expect_lidar,
                    start_driver=False,
                    vision_pose_topic=self.config.vision_pose_topic,
                )
            case "mavros":
                drone_config = MavrosConfig(
                    pose_source=PoseSource.VISION,
                    connection_string=self.config.connection_string,
                    expect_lidar=self.config.expect_lidar,
                    start_driver=False,
                )
            case _:
                raise ValueError(f"Drone type {self.config.drone_type} not available")

        drone = DroneFactory.create(self.config.drone_type, drone_config)

        if not isinstance(drone, VehicleDrone):
            raise TypeError(
                f"Expected VehicleDrone for drone_type={self.config.drone_type!r}"
            )

        return drone

    def _make_camera(self, callback) -> ImageHandler:
        if self.config.image_source.startswith("/"):
            return ImageHandler(
                self.config.image_source,
                image_processing_callback=callback,
                config=ROSConfig(topic=self.config.image_source),
            )
        if self.config.image_source == "C920":
            return ImageHandler(
                "C920",
                image_processing_callback=callback,
                config=C920Config(
                    name="down_camera",
                    profile=0,
                    fallback_device_index=0,
                ),
            )

        return ImageHandler(self.config.image_source)

    @staticmethod
    def _load_detector(
        label: str, source: str, conf: float, device: str = "auto"
    ) -> Detector:
        YASMIN_LOG_INFO(f"Loading Detector({label}) on device={device}...")
        if device == "cpu":
            # Must run before torch first touches CUDA.
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if (
            source
            and pathlib.Path(source).is_absolute()
            and not pathlib.Path(source).is_file()
        ):
            raise FileNotFoundError(
                f"{label} model does not exist at {source}. "
                "Rebuild and source the indoor package to update installed models."
            )
        detector = Detector(
            model_source=source, confidence_threshold=conf, device=device
        )
        detector.load()
        YASMIN_LOG_INFO(f"Detector({label}) loaded successfully!")

        return detector

    def _vision_callback(self, frame: np.ndarray) -> dict:
        vision_data = {
            "base_result": None,
            "pkg_result": None,
            "cross_result": None,
            "frame": frame,
            "annotated": None,  # YOLO drawing, for the detection log
        }
        blackboard = getattr(self, "blackboard", None)
        if blackboard is None or getattr(self, "ai_detector", None) is None:
            return vision_data

        active_model = bb_get(blackboard, "active_detector", "none")
        confidence = self.config.yolo_conf
        if active_model == "base":
            class_name = self.config.base_class_name
            key = "base_result"
        elif active_model == "package":
            class_name = self.config.pkg_class_name
            key = "pkg_result"
        elif active_model == "cross":
            class_name = self.config.cross_class_name
            key = "cross_result"
            confidence = self.config.cross_conf
        else:
            return vision_data

        takeoff_pose = bb_get(blackboard, "takeoff_pose")
        if takeoff_pose is None:
            return vision_data

        try:
            detection_options = {}
            surface_height = bb_get(blackboard, "active_surface_height")
            if surface_height is not None:
                detection_options["surface_height_m"] = surface_height
            elif active_model == "base":
                detection_options["physical_size_m"] = (
                    self.config.delivery_base_side_m,
                    self.config.delivery_base_side_m,
                )

            vision_data[key], annotated_frame = detect_takeoff_objects(
                frame,
                self.ai_detector,
                blackboard.get("drone"),
                takeoff_pose,
                self.config,
                class_name=class_name,
                confidence=confidence,
                **detection_options,
            )

        except Exception as exc:
            # Was a WARN that looked exactly like "nothing detected". Now an
            # ERROR (full traceback on a new error, then at most once per
            # second) and carried in vision_data for the detection log.
            message = f"{type(exc).__name__}: {exc}"
            vision_data["error"] = message
            last_message, last_time = self._last_vision_error
            now = time.monotonic()
            if message != last_message:
                YASMIN_LOG_ERROR(
                    f"[VISION] {active_model} detection failed, frame dropped:\n"
                    f"{format_exc()}"
                )
                self._last_vision_error = (message, now)
            elif now - last_time >= 1.0:
                YASMIN_LOG_ERROR(
                    f"[VISION] {active_model} detection still failing: {message}"
                )
                self._last_vision_error = (message, now)
            return vision_data

        if self.config.self_mask_px and vision_data[key]:
            vision_data[key] = self._drop_self_detections(vision_data[key], frame)
        vision_data["annotated"] = annotated_frame

        return vision_data

    def _drop_self_detections(self, objects: list, frame: np.ndarray) -> list:
        """Remove detections centered in Config.self_mask_px (the drone's own legs)."""
        h, w = frame.shape[:2]
        sx, sy = w / self.config.camera_width, h / self.config.camera_height
        kept = []
        for det, est in objects:
            u, v = det.center
            if not any(
                x1 * sx <= u <= x2 * sx and y1 * sy <= v <= y2 * sy
                for x1, y1, x2, y2 in self.config.self_mask_px
            ):
                kept.append((det, est))
        return kept
