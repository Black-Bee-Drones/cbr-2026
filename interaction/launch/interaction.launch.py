from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# launch argument -> CLI flag understood by interaction.sm_interaction
_OPTIONAL_ARGS = {
    "bases": "--bases",
    "camera": "--camera",
    "camera_facing": "--camera-facing",
    "approach_left": "--approach-left",
    "approach_forward": "--approach-forward",
    "approach_height": "--approach-height",
    "classifier": "--classifier",
    "backend": "--backend",
    "model_dir": "--model-dir",
    "takeoff_alt": "--takeoff-alt",
}


def _launch_setup(context, *args, **kwargs):
    cli = ["--config", LaunchConfiguration("config").perform(context)]
    for arg, flag in _OPTIONAL_ARGS.items():
        value = LaunchConfiguration(arg).perform(context)
        if value:
            cli.extend([flag, value])
    confirm = LaunchConfiguration("confirm").perform(context).lower()
    if confirm in ("true", "1"):
        cli.append("--confirm")
    elif confirm in ("false", "0"):
        cli.append("--no-confirm")
    if LaunchConfiguration("realsense").perform(context).lower() in ("true", "1"):
        cli.append("--realsense")

    return [
        Node(
            package="interaction",
            executable="sm_interaction",
            name="sm_interaction",
            output="screen",
            emulate_tty=True,
            arguments=cli,
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value="default"),
            DeclareLaunchArgument(
                "confirm",
                default_value="",
                description="true/false: wait for ENTER before takeoff and approach "
                "(empty = config default)",
            ),
            DeclareLaunchArgument(
                "realsense",
                default_value="false",
                description="true: detect with the forward D435i and skip the approach yaw",
            ),
        ]
        + [DeclareLaunchArgument(arg, default_value="") for arg in _OPTIONAL_ARGS]
        + [OpaqueFunction(function=_launch_setup)]
    )
