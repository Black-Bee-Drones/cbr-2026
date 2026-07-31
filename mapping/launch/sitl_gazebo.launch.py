"""CBR 2026 arena on Nectar ArduPilot SITL (indoor vision, direct MAVLink).

Frame (ENU, floor centered ±4 m):
  Takeoff 2.0×1.5 m at (-3.0, -3.25) — SW corner (Figura 3)
  Phase 4 shack 6×2×1.5 m in x∈[-2,4], y∈[-4,-2]
  Bases: 3 floor + 2 pedestals @1.0 m + 1 on P4 roof @1.54 m

Terminal 1 (nectar-sdk): make sim-start FIRMWARE=ardupilot ENV=indoor
Terminal 2: nectar-activate && ros2 launch mapping sitl_gazebo.launch.py
  (expect /vision_pose_node — feeder on 5760)
Terminal 3: nectar-activate && ros2 launch mapping simulation.launch.py
  (mission tcp:127.0.0.1:5762; keep mavros:=false)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

# Takeoff top center; yaw -90° = face south wall (banner / "Flying Robots Demo").
# Grid primary BACKWARD then flies into the open arena (+Y world); LEFT = +X world.
_DEFAULT_SPAWN = "-3.0 -3.25 0.70 0 0 -90"


def generate_launch_description():
    mapping_share = get_package_share_directory("mapping")
    models_dir = os.path.join(mapping_share, "simulation", "models")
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
