from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

# Mission args forwarded to interaction.launch.py (empty = config default).
_MISSION_ARGS = {
    "confirm": "",
    "bases": "",
    "camera": "",
    "camera_facing": "",
    "approach_left": "",
    "approach_forward": "",
    "approach_height": "",
    "classifier": "",
    "backend": "",
    "model_dir": "",
    "takeoff_alt": "",
}


def _launch_setup(context, *args, **kwargs):
    forwarded = {arg: LaunchConfiguration(arg).perform(context) for arg in _MISSION_ARGS}
    forwarded["config"] = LaunchConfiguration("config").perform(context)

    # Gazebo has no operator: webcam:=true drives the simulated drone with the
    # computer's webcam (you stand in front of the laptop, as if it were the drone).
    if LaunchConfiguration("webcam").perform(context).lower() in ("true", "1"):
        index = LaunchConfiguration("webcam_index").perform(context)
        forwarded["camera"] = f"webcam:{index}"
        # camera_facing stays the config default ("left"): stand in front of the
        # webcam as if it were the drone's left C920.

    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                [
                    PathJoinSubstitution(
                        [FindPackageShare("interaction"), "launch", "interaction.launch.py"]
                    )
                ]
            ),
            launch_arguments=forwarded.items(),
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value="sitl"),
            DeclareLaunchArgument(
                "webcam", default_value="false", description="use the computer webcam"
            ),
            DeclareLaunchArgument("webcam_index", default_value="0", description="/dev/videoN"),
        ]
        + [DeclareLaunchArgument(arg, default_value=value) for arg, value in _MISSION_ARGS.items()]
        + [OpaqueFunction(function=_launch_setup)]
    )
