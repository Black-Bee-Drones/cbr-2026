from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

# Mission args forwarded to interaction.launch.py (empty = config default).
# Gazebo has no operator: use camera:=webcam camera_facing:=front to drive the
# simulated drone with your own hands.
_MISSION_ARGS = {
    "confirm": "",
    "bases": "",
    "camera": "",
    "camera_facing": "",
    "operator_x": "",
    "operator_y": "",
    "standoff": "",
    "altitude": "",
    "takeoff_alt": "",
}


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument("config", default_value="sitl")]
        + [DeclareLaunchArgument(arg, default_value=value) for arg, value in _MISSION_ARGS.items()]
        + [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    [
                        PathJoinSubstitution(
                            [FindPackageShare("interaction"), "launch", "interaction.launch.py"]
                        )
                    ]
                ),
                launch_arguments={
                    arg: LaunchConfiguration(arg) for arg in ["config", *_MISSION_ARGS]
                }.items(),
            ),
        ]
    )
