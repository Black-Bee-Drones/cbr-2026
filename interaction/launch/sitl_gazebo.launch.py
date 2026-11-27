"""CBR 2026 arena on Nectar ArduPilot SITL (indoor vision, direct MAVLink).

Reuses the arena model of mapping_v2 (build mapping_v2 too). Same spawn as
mapping_v2: takeoff pad at (-3.0, -3.25) facing +Y (north); the operator
stands at the arena centre (0, 0). The approach turns 90 deg right and moves
3 m east over the Phase 4 maze, leaving the operator on the drone's left, in
the left camera.

Terminal 1 (nectar-sdk): make sim-start FIRMWARE=ardupilot ENV=indoor
Terminal 2: nectar-activate && ros2 launch interaction sitl_gazebo.launch.py
Terminal 3: nectar-activate && ros2 launch interaction simulation.launch.py
  (the sitl profile reads the laptop webcam: control the drone with your hands)
Viewer:     ros2 run rqt_image_view rqt_image_view /interaction/image/compressed
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

_DEFAULT_SPAWN = "-3.0 -3.25 0.70 0 0 90"


def generate_launch_description():
    models_dir = os.path.join(
        get_package_share_directory("mapping_v2"), "simulation", "models"
    )
    nectar_share = get_package_share_directory("nectar")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "spawn_pose",
                default_value=_DEFAULT_SPAWN,
                description='Iris pose "x y z roll pitch yaw" (degrees)',
            ),
            DeclareLaunchArgument(
                "mavros",
                default_value="false",
                description="false = Gazebo + vision feeder only (mission on SERIAL1)",
            ),
            DeclareLaunchArgument("headless", default_value="false"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(nectar_share, "launch", "sitl_gazebo.launch.py")
                ),
                launch_arguments={
                    "world": "indoor",
                    "vision": "true",
                    "scenery": "model://cbr_arena",
                    "spawn_pose": LaunchConfiguration("spawn_pose"),
                    "resource_path": models_dir,
                    "mavros": LaunchConfiguration("mavros"),
                    "headless": LaunchConfiguration("headless"),
                }.items(),
            ),
        ]
    )
