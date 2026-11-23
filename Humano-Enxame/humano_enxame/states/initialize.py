import datetime
import os
import time

import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from yasmin_ros.yasmin_node import YasminNode
from nectar.control.protocols import Drone
from nectar.control.vehicle import LocalPose
from nectar.control import (
    DroneFactory,
    MavrosConfig,
    PoseSource,
    MavlinkConfig, 
    VehicleDrone,
    
)

from nectar.vision import (
    ImageHandler,
    OpenCVConfig,
    ROSConfig,
    C920Config
)
from config import Config



def _build_drone(cfg : Config) -> Drone:
    
    yasmin.YASMIN_LOG_WARN("ENTROU!")
    
    if cfg.sim_mode == False:
        
        yasmin.YASMIN_LOG_WARN("ENTROU!")
        
        if cfg.drone_type == 'mavros':
            drone_config = (
                MavrosConfig(pose_source=PoseSource.VISION,
                             connection_string=cfg.connection_string,
                             expect_lidar=cfg.expect_lidar,
                             start_driver=cfg.start_driver
                )
            )
                
        elif cfg.drone_type == 'mavlink':
            
            yasmin.YASMIN_LOG_WARN("ENTROU!")
            
            drone_config = (
                MavlinkConfig(
                    pose_source=PoseSource.VISION,
                    connection_string=cfg.connection_string,
                    expect_lidar=cfg.expect_lidar,
                    start_driver=False,
                    
                )
            )
            
            yasmin.YASMIN_LOG_WARN("ENTROU!")
        
        else:
            raise ValueError(f"Unsupported drone_type: {cfg.drone_type}")
    else:
        
        
        
        if cfg.drone_type == "mavros":
            drone_config = MavrosConfig(
                            pose_source=PoseSource.VISION,
                            connection_string="tcp://127.0.0.1:5760",
                            expect_lidar=True,
                        )
        elif cfg.drone_type == "mavlink":
            drone_config = MavlinkConfig(
                                pose_source=PoseSource.VISION,
                                connection_string="tcp://127.0.0.1:5762",
                                expect_lidar=True,
                            )
        else:
            raise ValueError(f"Unsupported drone_type: {cfg.drone_type}")
        
        yasmin.YASMIN_LOG_WARN("PASSOU!")
        
    drone = DroneFactory.create(cfg.drone_type, drone_config)
        
    if not isinstance(drone, VehicleDrone):
        raise TypeError(
            f"Expected VehicleDrone for drone_type={cfg.drone_type!r}, "
            f"got {type(drone).__name__}"
        )
        
    return drone


def _build_camera(cfg : Config) -> ImageHandler:
    
    if cfg.sim_mode == True:
        device = 0 if cfg.main_camera_device is None else cfg.main_camera_device
        camera = ImageHandler(
                    image_source="webcam",
                    config=OpenCVConfig(device_index=device),
                )
    elif cfg.with_c920 and cfg.main_camera_device is not None:
        camera = ImageHandler(
            image_source="webcam",
            config=OpenCVConfig(
                device_index=cfg.main_camera_device,
                width=1280,
                height=720,
                autofocus=False,
                focus=0,
            ),
        )
    elif cfg.with_c920:
        camera = ImageHandler(
            image_source="c920",
            config=C920Config(
                profile=1,  # 1280x720; 0 = 640x480, 2 = 1920x1080
                fallback_device_index=0,
            ),
        )
    else: 
        camera = ImageHandler(
            image_source=cfg.image_source,
            config=ROSConfig(topic=cfg.image_source)
        )
    
    return camera


def _build_side_camera(cfg : Config) -> ImageHandler:

    return ImageHandler(
        image_source="webcam",
        config=OpenCVConfig(
            device_index=cfg.side_camera_device, width=1280, height=720
        ),
    )


def _device_path(device : int | str | None) -> str | None:
    """Caminho real do dispositivo (2, '/dev/video2' e links by-id viram '/dev/video2')."""

    if device is None:
        return None
    if isinstance(device, int):
        device = f"/dev/video{device}"
    return os.path.realpath(device)


def _main_camera_device(cfg : Config, camera : ImageHandler) -> int | str | None:
    """Dispositivo em uso pela câmera principal, ou None se for um tópico ROS."""

    if cfg.sim_mode:
        return 0 if cfg.main_camera_device is None else cfg.main_camera_device
    if not cfg.with_c920:
        return None
    if cfg.main_camera_device is not None:
        return cfg.main_camera_device
    return getattr(camera.camera, "_device", None)   # achado pelo driver da C920


def _open_side_camera(cfg : Config, main_device : int | str | None) -> ImageHandler | None:
    """Abre a câmera lateral. Se falhar, a missão segue só com a principal."""

    camera = None
    try:
        if _device_path(cfg.side_camera_device) == _device_path(main_device):
            raise ValueError(
                f"same device as main camera ({_device_path(main_device)}), "
                "check main_camera_device/side_camera_device in config.py"
            )

        camera = _build_side_camera(cfg)
        camera.open()

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if camera.take_photo() is not None:
                return camera
            time.sleep(0.1)

        reason = "no frames received"
    except Exception as e:
        reason = str(e)

    yasmin.YASMIN_LOG_ERROR(
        f"Side camera (device {cfg.side_camera_device}) unavailable: {reason}. "
        "Camera switch DISABLED."
    )
    if camera is not None:
        try:
            camera.cleanup()
        except Exception as e:
            yasmin.YASMIN_LOG_WARN(f"Failed to release side camera: {e}")
    return None


class Initialize(State):
    def __init__(self, config : Config):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.config: Config = config
        self.node = YasminNode.get_instance()


    def execute(self, blackboard: Blackboard):
        
        cfg : Config = self.config
        
        try:
            
            blackboard["config"] = cfg
             
            yasmin.YASMIN_LOG_INFO("Initializing Drone...")

            # ---- DRONE -----
                
            drone = _build_drone(cfg=cfg)
            
            if not isinstance(drone, VehicleDrone):
                raise TypeError(
                    f"Expected VehicleDrone for drone_type={cfg.drone_type!r}, "
                    f"got {type(drone).__name__}"
                )
            blackboard["drone"] = drone
            yasmin.YASMIN_LOG_INFO("Drone succesfully created!.")

        

            #---- CAMERA ----
            yasmin.YASMIN_LOG_INFO("Initializing Camera...")
            
            camera = _build_camera(cfg)
            
            blackboard['camera'] = camera
            
            camera.open()
            frame = camera.take_photo()
            
            #-----------------MUDAR--------------------------------------
            
            camera.open()
            frame = None
            deadline = time.monotonic() + 5
            while frame is None and time.monotonic() < deadline:
                frame = camera.take_photo()
                if frame is None:
                    time.sleep(0.1)

            if frame is None:
                yasmin.YASMIN_LOG_ERROR("Failed to get frame from camera.")
                return ABORT


            blackboard["camera"] = camera
            main_device = _main_camera_device(cfg, camera)
            yasmin.YASMIN_LOG_INFO(f"Camera ready! (device: {_device_path(main_device) or cfg.image_source})")

            #---- CAMERA LATERAL ----
            if cfg.pose_mode and cfg.camera_switch_enabled:
                yasmin.YASMIN_LOG_INFO("Initializing side camera...")
                side_camera = _open_side_camera(cfg, main_device)
                if side_camera is not None:
                    blackboard["side_camera"] = side_camera
                    yasmin.YASMIN_LOG_INFO(
                        f"Side camera ready! (device: {_device_path(cfg.side_camera_device)}, "
                        f"side: {cfg.side_camera_side})"
                    )
            else:
                yasmin.YASMIN_LOG_INFO("Camera switch by gesture is disabled")
            
            blackboard["home"] = drone.local_pose
            home = blackboard['home']
            
            yasmin.YASMIN_LOG_INFO(f"Home Pose : ({home.position.x}, {home.position.y})")

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Initialize failed: {e}")
            return ABORT

        return SUCCEED
    

