import pathlib
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from traceback import format_exc
from typing import Final, Literal

import cv2
import numpy as np
from nectar.ai import Detector
from nectar.control import (
    DroneFactory,
    MavlinkConfig,
    MavrosConfig,
    PIDController,
    PoseSource,
)
from nectar.control.vehicle.drone import VehicleDrone
from nectar.vision.camera.factory import C920Config, ROSConfig
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery import Config
from pkg_delivery.battery_telemetry import VoltageMonitor
from pkg_delivery.states.recognition.mapping_utils import detect_takeoff_objects

_JPEG_QUALITY: Final = 80

# TODO: fazer o cálculo de quanto cada estado gastou de bateria, é manerinho


class Initialize(State):
    """
    Subsystem initialization state for the Yasmin state machine.

    Loads the computer vision models (YOLO) in parallel through a
    ThreadPoolExecutor, creates the drone interface, the camera handler and
    the battery telemetry, and starts the asynchronous debug image saver.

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
    _save_dirs : set of str
        Debug folders that have already been created on disk.
    _save_q : Optional[queue.Queue]
        Thread-safe queue used to enqueue images to be saved without blocking.
    _save_thread : Optional[threading.Thread]
        Background thread dedicated to writing images to disk.
    _debug_root : Optional[pathlib.Path]
        Root directory where the visual logs of the current run are stored.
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
        self._save_dirs: set[str] = set()
        self._save_q: queue.Queue = queue.Queue()
        self._save_thread: threading.Thread = threading.Thread()
        self._debug_root: pathlib.Path = pathlib.Path()

    def execute(self, blackboard: Blackboard) -> str:
        """
        Run the concurrent initialization of all system components.

        Parameters
        ----------
        blackboard : Blackboard
            Shared data board of the state machine.

        Returns
        -------
        str
            State outcome: `SUCCEED` if every component was initialized
            correctly, or `CANCEL` if any exception was raised.
        """
        try:
            blackboard.set("drone", self._make_drone())
            camera = self._make_camera(self._vision_callback)
            YASMIN_LOG_INFO(
                f"{camera.camera} ready, callback: {camera.image_processing_callback}"
            )
            blackboard.set("camera", camera)

            # Load both models in parallel to reduce startup time.
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut_model = pool.submit(
                    self._load_detector,
                    "model",
                    self.config.ai_model_source,
                    self.config.yolo_conf,
                )

                self.blackboard = blackboard
                self._start_debug_handler()

                self.ai_detector = fut_model.result()

                blackboard.set("config", self.config)

                blackboard.set("active_detector", "none")
                # Attach the unified processing callback to the camera.

                blackboard.set("battery", VoltageMonitor())

                # Store the models on the blackboard for other states.
                blackboard.set("ai_detector", self.ai_detector)

                blackboard.set("target_package", 0)

                blackboard.set("mapped_packages", [])
                blackboard.set("mapped_bases", [])
                blackboard.set("used_bases", [])
                blackboard.set("collected_packages", [])

                pidx, pidy, pidw = self._build_pid("p_rtl")
                blackboard.set("precision_rtl_pidx", pidx)
                blackboard.set("precision_rtl_pidy", pidy)
                blackboard.set("precision_rtl_pidw", pidw)

                pidx, pidy, pidw = self._build_pid("align")
                blackboard.set("align_pidx", pidx)
                blackboard.set("align_pidy", pidy)
                blackboard.set("align_pidw", pidw)

                if (
                    type(self.config.pkg_catch_servo_aux_out) is not int
                    or self.config.pkg_catch_servo_aux_out < 0
                    or type(self.config.pkg_catch_servo_pwm) is not int
                    or self.config.pkg_catch_servo_pwm <= 0
                ):
                    YASMIN_LOG_ERROR("Invalid pickup servo parameters in Config.")
                    return ABORT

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
            self._stop_debug_handler()
            return ABORT

    def _make_drone(self) -> VehicleDrone:
        """
        Create the drone interface according to the configured drone type.

        Returns
        -------
        VehicleDrone
            Concrete drone control interface.

        Raises
        ------
        ValueError
            If the configured drone type is unknown or unsupported.
        TypeError
            If the object built by the factory is not a `VehicleDrone`.
        """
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
        """
        Create the camera handler according to the configured image source.

        Returns
        -------
        ImageHandler
            Object responsible for capturing and providing image frames.
        """
        if self.config.image_source.startswith("/"):
            return ImageHandler(
                self.config.image_source,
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
    def _load_detector(label: str, source: str, conf: float) -> Detector:
        """
        Load and initialize a YOLO object detection model.

        Parameters
        ----------
        label : str
            Human-readable detector identifier (e.g.: 'package', 'land').
        source : str
            Path to the model file (e.g.: .pt).
        conf : float
            Confidence threshold used for detections.

        Returns
        -------
        Detector
            Loaded computer vision detector.

        Raises
        ------
        FileNotFoundError
            If the given path is absolute and the model file does not exist.
        """
        YASMIN_LOG_INFO(f"Loading Detector({label})...")
        if (
            source
            and pathlib.Path(source).is_absolute()
            and not pathlib.Path(source).is_file()
        ):
            raise FileNotFoundError(
                f"{label} model does not exist at {source}. "
                "Rebuild and source the indoor package to update installed models."
            )
        detector = Detector(model_source=source, confidence_threshold=conf)
        detector.load()
        YASMIN_LOG_INFO(f"Detector({label}) loaded successfully!")

        return detector

    def _start_debug_handler(self) -> None:
        """
        Start the asynchronous debug image saving infrastructure.

        Creates a timestamped directory on disk, sets up the FIFO queue and
        starts the worker thread that writes images without blocking the
        state machine.
        """
        self._stop_debug_handler()
        self._save_dirs.clear()

        start = datetime.now()
        debug_root = (
            pathlib.Path.home()
            / "ros2_ws"
            / "cbr26"
            / start.strftime("%Y-%m-%d_%H-%M-%S")
        )
        debug_root.mkdir(parents=True, exist_ok=True)
        self._debug_root = debug_root

        def save_worker(q: queue.Queue) -> None:
            """
            Consume the image queue and write each frame to disk.

            Parameters
            ----------
            q : queue.Queue
                Thread-safe queue holding (path, image) tuples. A `None`
                item signals the worker to exit.
            """
            while True:
                try:
                    item = q.get()
                    if item is None:
                        return
                    path, image = item
                    success = cv2.imwrite(
                        str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY]
                    )
                    if not success:
                        YASMIN_LOG_ERROR(
                            f"OpenCV I/O failure while writing frame: {path}"
                        )
                except Exception as e:
                    YASMIN_LOG_ERROR(f"Exception in image saving thread: {e}")

        save_q: queue.Queue = queue.Queue(maxsize=24)
        self._save_q = save_q

        save_thread = threading.Thread(target=save_worker, args=(save_q,), daemon=True)
        self._save_thread = save_thread
        save_thread.start()

        if self.blackboard is not None:
            self.blackboard.set("debug_root", self._debug_root)
            self.blackboard.set("save_jpg", self._save_jpg)
            self.blackboard.set("stop_debug_handler", self._stop_debug_handler)

    def _stop_debug_handler(self) -> None:
        """
        Signal the saving thread to stop and wait for it to finish.

        Puts a `None` sentinel in the queue so the worker leaves its loop,
        then joins the thread with a safety timeout.
        """
        q = self._save_q
        thread = self._save_thread

        if q is not None and thread is not None and thread.is_alive():
            try:
                q.put(None, timeout=1.0)
            except queue.Full:
                YASMIN_LOG_ERROR(
                    "Image queue is full; stopping saver thread without sentinel."
                )
            thread.join(timeout=3.0)

    def _save_jpg(self, folder: str, stem: str, image: np.ndarray) -> None:
        """
        Enqueue an image frame to be written to disk asynchronously.

        Frames are silently dropped if the queue is full or if the debug
        handler is not running.

        Parameters
        ----------
        folder : str
            Destination folder name inside the debug root directory.
        stem : str
            Prefix of the file name.
        image : np.ndarray
            Frame as a NumPy array (OpenCV BGR) to be saved.
        """
        q = self._save_q
        debug_root = self._debug_root

        if image is None or debug_root is None or q is None:
            return

        if folder not in self._save_dirs:
            (debug_root / folder).mkdir(parents=True, exist_ok=True)
            self._save_dirs.add(folder)

        now = datetime.now()
        path = debug_root / folder / now.strftime(f"{stem}-%Y-%m-%d_%H-%M-%S-%f.jpg")
        try:
            q.put_nowait((path, image.copy()))
        except queue.Full:
            pass

    def _vision_callback(self, frame: np.ndarray) -> dict:
        """
        Dynamic callback:  Checks which state is active through the blackboard
        Use blackboard.set("active_detector", "") in execute of
        """

        if self.ai_detector is None:
            YASMIN_LOG_WARN("No detector available to _vision_callback")

        active_model = (
            self.blackboard.get("active_detector") if self.blackboard else "none"
        )

        vision_data = {"base_result": None, "pkg_result": None, "frame": frame}
        class_name = ""
        key = ""

        YASMIN_LOG_INFO(f"Running vision callback on {active_model} model")

        if active_model == "base":
            class_name = self.config.base_class_name
            key = "base_result"
        if active_model == "package":
            class_name = self.config.pkg_class_name
            key = "pkg_result"

        try:
            vision_data[key], annotated_frame = detect_takeoff_objects(
                frame,
                self.ai_detector,
                self.blackboard.get("drone"),
                self.blackboard.get("takeoff_pose"),
                self.config,
                class_name=class_name,
                confidence=self.config.yolo_conf,
                physical_size_m=(
                    self.config.delivery_base_width_m,
                    self.config.delivery_base_length_m,
                ),
            )

        except Exception:
            YASMIN_LOG_WARN(format_exc())
            return vision_data

        self._save_jpg(key, "raw", frame)
        self._save_jpg(key, "annotated", annotated_frame)

        return vision_data

    def _build_pid(self, state: Literal["p_rtl", "align"]) -> list[PIDController]:
        pids: list[PIDController] = []
        config = self.config
        match state:
            case "p_rtl":
                pids.append(
                    PIDController(
                        kp=config.precision_rtl_pidx_kp,
                        kd=config.precision_rtl_pidx_kd,
                        ki=config.precision_rtl_pidx_ki,
                        setpoint=config.precision_rtl_pidx_setpoint,
                        output_limits=config.precision_rtl_pidx_output_limits,
                        integral_limits=config.precision_rtl_pidx_integral_limits,
                        output_deadband=config.precision_rtl_pidx_output_deadband,
                    )
                )

                pids.append(
                    PIDController(
                        kp=config.precision_rtl_pidy_kp,
                        kd=config.precision_rtl_pidy_kd,
                        ki=config.precision_rtl_pidy_ki,
                        setpoint=config.precision_rtl_pidy_setpoint,
                        output_limits=config.precision_rtl_pidy_output_limits,
                        integral_limits=config.precision_rtl_pidy_integral_limits,
                        output_deadband=config.precision_rtl_pidy_output_deadband,
                    )
                )

                pids.append(
                    PIDController(
                        kp=config.precision_rtl_pidw_kp,
                        kd=config.precision_rtl_pidw_kd,
                        ki=config.precision_rtl_pidw_ki,
                        setpoint=config.precision_rtl_pidw_setpoint,
                        output_limits=config.precision_rtl_pidw_output_limits,
                        integral_limits=config.precision_rtl_pidw_integral_limits,
                        output_deadband=config.precision_rtl_pidw_output_deadband,
                    )
                )

            case "align":
                pids.append(
                    PIDController(
                        kp=config.controller_pkg_p_xy,
                        ki=config.controller_pkg_i_xy,
                        kd=config.controller_pkg_d_xy,
                        output_limits=config.pkg_output_limits,
                        setpoint=0.0,
                    )
                )

                pids.append(
                    PIDController(
                        kp=config.controller_pkg_p_xy,
                        ki=config.controller_pkg_i_xy,
                        kd=config.controller_pkg_d_xy,
                        output_limits=config.pkg_output_limits,
                        setpoint=0.0,
                    )
                )

                pids.append(
                    PIDController(
                        kp=config.controller_pkg_yaw_kp,
                        ki=config.controller_pkg_i_xy,
                        kd=config.controller_pkg_d_xy,
                        output_limits=(-0.4, 0.4),
                        setpoint=0.0,
                    )
                )

        return pids
