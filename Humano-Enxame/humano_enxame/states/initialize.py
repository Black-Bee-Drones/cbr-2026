import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from yasmin_ros.yasmin_node import YasminNode

from nectar.control import (
    DroneFactory,
    MavrosConfig,
    PoseSource
)

from nectar.vision import ImageHandler, ROSDepthConfig


from ..constants import D435I_ALIGNED_DEPTH_TOPIC, D435I_COLOR_TOPIC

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

            cam_config = ROSDepthConfig(
                topic=D435I_COLOR_TOPIC,
                compressed=False,
                depth_topic=D435I_ALIGNED_DEPTH_TOPIC,
                depth_compressed=False,
                depth_encoding="passthrough",
            )
            camera = ImageHandler(
                image_source="ros_depth",
                config=cam_config,
            )

            camera.open()
            frame = camera.take_photo(timeout_sec=3.0)

            if frame is None:
                yasmin.YASMIN_LOG_ERROR("Failed to get frame from camera.")
                camera.cleanup()
                return ABORT

            depth_frame = camera.camera.get_depth_frame(wait_for_new=True, timeout=3.0)
            if depth_frame is None:
                yasmin.YASMIN_LOG_ERROR(
                    f"Failed to get depth frame from {D435I_ALIGNED_DEPTH_TOPIC}."
                )
                camera.cleanup()
                return ABORT

            blackboard["camera"] = camera
            yasmin.YASMIN_LOG_INFO(
                f"D435i color and aligned depth ready: {D435I_COLOR_TOPIC}, "
                f"{D435I_ALIGNED_DEPTH_TOPIC}"
            )

        except Exception as e:
            if camera is not None:
                camera.cleanup()
            yasmin.YASMIN_LOG_ERROR(f"Camera failed: {e}")
            return ABORT

        return SUCCEED
