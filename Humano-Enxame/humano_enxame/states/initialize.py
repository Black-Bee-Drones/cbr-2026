import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from yasmin_ros.yasmin_node import YasminNode

from nectar.control import (
    DroneFactory,
    MavrosConfig,
    PoseSource
)

from nectar.vision import ImageHandler, ROSConfig



#NOTE talvez criar função de monitorar bateria

class Initialize(State):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.node = YasminNode.get_instance()


    def execute(self, blackboard: Blackboard):
        try:

            yasmin.YASMIN_LOG_INFO("Initializing Drone...")

            config = (
                MavrosConfig(pose_source=PoseSource.VISION ) #NOTE vision pois é indoor
            )
            drone = DroneFactory.create("mavros", config)
            blackboard["drone"] = drone
            yasmin.YASMIN_LOG_INFO("Drone succesfully created!.")

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Drone failed: {e}")
            return ABORT


        camera = None
        try:
            yasmin.YASMIN_LOG_INFO("Initializing Camera...")


            camera = ImageHandler(
                image_source='/webcam', #muda dependendo do tópico da camera
                config=ROSConfig(topic="/webcam"),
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

