from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    cli = [
        "--config",
        LaunchConfiguration("config").perform(context),
        "--bases",
        LaunchConfiguration("bases").perform(context),
    ]

    optionals = {
        "--search-alt": LaunchConfiguration("search_alt").perform(context),
        "--center-alt": LaunchConfiguration("center_alt").perform(context),
        "--duplicate-radius": LaunchConfiguration("duplicate_radius").perform(context),
        "--grid-spacing": LaunchConfiguration("grid_spacing").perform(context),
        "--model": LaunchConfiguration("model").perform(context),
        "--conf": LaunchConfiguration("conf").perform(context),
        "--camera": LaunchConfiguration("camera").perform(context),
    }
    for flag, value in optionals.items():
        if value:
            cli.extend([flag, value])

    return [
        Node(
            package="mapping",
            executable="mangalarga",
            name="mangalarga",
            output="screen",
            arguments=cli,
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value="default"),
            DeclareLaunchArgument("bases", default_value="6"),
            DeclareLaunchArgument("search_alt", default_value=""),
            DeclareLaunchArgument("center_alt", default_value=""),
            DeclareLaunchArgument("duplicate_radius", default_value=""),
            DeclareLaunchArgument("grid_spacing", default_value=""),
            DeclareLaunchArgument("model", default_value=""),
            DeclareLaunchArgument("conf", default_value=""),
            DeclareLaunchArgument("camera", default_value=""),
            OpaqueFunction(function=_launch_setup),
        ]
    )
