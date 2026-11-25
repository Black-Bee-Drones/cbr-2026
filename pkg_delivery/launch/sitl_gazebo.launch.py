"""CBR 2026 Phase 2 arena on Nectar ArduPilot SITL (indoor vision, direct MAVLink).

Frame (ENU, floor centered ±4 m):
  Takeoff 2.0×1.5 m at (-3.0, -3.25) — SW corner (Figura 3)
  Phase 4 shack 6×2×1.5 m in x∈[-2,4], y∈[-4,-2]
  Pickup: 3 bases with kits on the P4 roof @1.54 m (y=-3.25)
  Delivery: floor (0.0, 0.5), floor (-2.5, 2.0), pedestal 1.0 m (3.0, -1.0)

Terminal 1 (nectar-sdk): make sim-start FIRMWARE=ardupilot ENV=indoor
Terminal 2: nectar-activate && ros2 launch pkg_delivery sitl_gazebo.launch.py
  (expect /vision_pose_node — feeder on 5760)
Terminal 3: nectar-activate && python3 -m pkg_delivery.mangalarga --config sitl
  (mission tcp:127.0.0.1:5762; keep mavros:=false)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

# Takeoff top center; yaw +90° = face north (backwards, away from the south
# wall banner). RIGHT = +X world = the Phase 4 maze.
_DEFAULT_SPAWN = "-3.0 -3.25 0.70 0 0 90"


def generate_launch_description():
    pkg_share = get_package_share_directory("pkg_delivery")
    models_dir = os.path.join(pkg_share, "simulation", "models")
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
                    "scenery": "model://cbr_phase2_arena",
                    "spawn_pose": LaunchConfiguration("spawn_pose"),
                    "resource_path": models_dir,
                    "mavros": LaunchConfiguration("mavros"),
                    "headless": LaunchConfiguration("headless"),
                }.items(),
            ),
        ]
    )
