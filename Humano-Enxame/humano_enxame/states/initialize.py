import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from yasmin_ros.yasmin_node import YasminNode
import time

from nectar.control import (
    DroneFactory,
    MavrosConfig,
    PoseSource
)
from nectar.vision import ImageHandler, OpenCVConfig, ROSConfig

from ..constants import SIM_MODE



#NOTE talvez criar função de monitorar bateria

class Initialize(State):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.node = YasminNode.get_instance()


    def execute(self, blackboard: Blackboard):
        try:

            yasmin.YASMIN_LOG_INFO("Initializing Drone...")

            if SIM_MODE:
                # O Nectar indoor SITL expõe MAVROS em SERIAL0 (TCP 5760) e
                # usa ExternalNav para estimar a posição no Gazebo.
                config = MavrosConfig(
                    pose_source=PoseSource.VISION,
                    connection_string="tcp://127.0.0.1:5760",
                    expect_lidar=True,
                )
            else:
                config = MavrosConfig(pose_source=PoseSource.VISION)
            drone = DroneFactory.create("mavros", config)
            blackboard["drone"] = drone
            yasmin.YASMIN_LOG_INFO("Drone succesfully created!.")

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Drone failed: {e}")
            return ABORT


        camera = None
        try:
            yasmin.YASMIN_LOG_INFO("Initializing Camera...")


            if SIM_MODE:
                # Na simulação, a IA usa a webcam USB ligada a este computador.
                camera = ImageHandler(
                    image_source="webcam",
                    config=OpenCVConfig(device_index=0),
                )
            else:
                # No hardware, consome o tópico ROS da câmera do drone.
                camera = ImageHandler(
                    image_source="/webcam",
                    config=ROSConfig(topic="/webcam"),
                )
            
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

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Camera failed: {e}")
            return ABORT

        return SUCCEED

