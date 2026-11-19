import datetime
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
        camera = ImageHandler(
                    image_source="webcam",
                    config=OpenCVConfig(device_index=0),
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
            yasmin.YASMIN_LOG_INFO(f"Camera ready!")
            
            blackboard["home"] = drone.local_pose
            home = blackboard['home']
            
            yasmin.YASMIN_LOG_INFO(f"Home Pose : ({home.position.x}, {home.position.y})")

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Initialize failed: {e}")
            return ABORT

        return SUCCEED
    

