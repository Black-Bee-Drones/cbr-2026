from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value="sitl"),
            DeclareLaunchArgument("bases", default_value="6"),
            DeclareLaunchArgument("search_alt", default_value=""),
            DeclareLaunchArgument("center_alt", default_value=""),
            DeclareLaunchArgument("duplicate_radius", default_value=""),
            DeclareLaunchArgument("grid_spacing", default_value=""),
            DeclareLaunchArgument("model", default_value=""),
            DeclareLaunchArgument("conf", default_value=""),
            DeclareLaunchArgument("camera", default_value=""),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("mapping"), "launch", "mangalarga.launch.py"]
                        )
                    ]
                ),
                launch_arguments={
                    "config": LaunchConfiguration("config"),
                    "bases": LaunchConfiguration("bases"),
                    "search_alt": LaunchConfiguration("search_alt"),
                    "center_alt": LaunchConfiguration("center_alt"),
                    "duplicate_radius": LaunchConfiguration("duplicate_radius"),
                    "grid_spacing": LaunchConfiguration("grid_spacing"),
                    "model": LaunchConfiguration("model"),
                    "conf": LaunchConfiguration("conf"),
                    "camera": LaunchConfiguration("camera"),
                }.items(),
            ),
        ]
    )
