"""Starts the tracker node. Remap `detections` to your detector's topic; other
parameters go into a YAML file given as `params_file`."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def tracker_node(context):
    params_file = LaunchConfiguration("params_file").perform(context)
    return [Node(
        package="robot_perception_ros",
        executable="tracker_node",
        name="robot_perception_node",
        # The file comes last: what it sets counts.
        parameters=[{
            "tracking_frame": LaunchConfiguration("tracking_frame"),
            "engine_executable": LaunchConfiguration("engine_executable"),
        }] + ([params_file] if params_file else []),
        remappings=[("detections", LaunchConfiguration("detections"))],
        output="screen",
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("detections", default_value="detections", description="the detector's topic"),
        DeclareLaunchArgument("tracking_frame", default_value="odom", description="a fixed frame"),
        DeclareLaunchArgument("engine_executable", default_value="robot-perception"),
        DeclareLaunchArgument("params_file", default_value="", description="YAML file with node parameters"),
        OpaqueFunction(function=tracker_node),
    ])
