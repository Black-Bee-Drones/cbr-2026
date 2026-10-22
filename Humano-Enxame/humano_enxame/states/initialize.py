import datetime

import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from yasmin_ros.yasmin_node import YasminNode

from nectar.control import (
    DroneFactory,
    MavrosConfig,
    PoseSource, #NOTE mudar para vision sourcee
)
from nectar.vision import ImageHandler, OpenCVConfig


from ..constants import (
    IMAGE_WIDTH,
    IMAGE_HEIGHT
)

class Initialize(State):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.node = YasminNode.get_instance()


    def execute(self, blackboard: Blackboard):
        try:
             
            yasmin.YASMIN_LOG_INFO("Initializing Drone...")

            config = (
                MavrosConfig(pose_source=PoseSource.GPS ) #NOTE tem que ver como vai ser para indoor, PoseSOURCE != gps
            )
            drone = DroneFactory.create("mavros", config)
            blackboard["drone"] = drone
            yasmin.YASMIN_LOG_INFO("Drone succesfully created!.")

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Drone failed: {e}")
            return ABORT


        try:
            yasmin.YASMIN_LOG_INFO("Initializing Camera...")

            cam_config = OpenCVConfig(width=IMAGE_WIDTH, height=IMAGE_HEIGHT)

            camera = ImageHandler(
                image_source='/webcam', #muda dependendo do tópico da camera
                config=cam_config,
                image_processing_callback=self.camera_callback,
            )
            
            camera.open()
            frame = camera.take_photo()

            if frame is None:
                yasmin.YASMIN_LOG_ERROR("Failed to get frame from camera.")
                return ABORT

            blackboard["camera"] = camera
            yasmin.YASMIN_LOG_INFO(f"Camera ready!")

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Camera failed: {e}")
            return ABORT

        return SUCCEED
    
    def camera_callback(self, image):
        return image #NOTE caso quisermos utilizar algum tipo de processamento de imagem