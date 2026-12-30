"""Starts the tracker node. Remap `detections` to your detector's topic; other
parameters go into a YAML file given as `params_file`. A node that ends is started
again after a second (not after Ctrl-C), unless `respawn:=false`."""

import time

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def tracker_node(context):
    params_file = LaunchConfiguration("params_file").perform(context)
    respawn = LaunchConfiguration("respawn").perform(context).lower() in ("true", "1")
    nodes = []
    if LaunchConfiguration("approach").perform(context).lower() in ("true", "1"):
        nodes.append(Node(
            package="robot_perception_ros", executable="approach_node", name="approach",
            parameters=[{"base_frame": LaunchConfiguration("base_frame")}] + ([params_file] if params_file else []),
            output="screen", respawn=respawn, respawn_delay=1.0))
    return nodes + [Node(
        package="robot_perception_ros",
        executable="tracker_node",
        name="robot_perception_node",
        # The file comes last: what it sets counts.
        parameters=[{
            "tracking_frame": LaunchConfiguration("tracking_frame"),
            "engine_executable": LaunchConfiguration("engine_executable"),
            "mode": LaunchConfiguration("mode"),
            "base_frame": LaunchConfiguration("base_frame"),
            "rectified": ParameterValue(LaunchConfiguration("rectified"), value_type=bool),
            # The same for every start of the node, so that it does not use ids again.
            "ids_since": time.monotonic(),
        }] + ([params_file] if params_file else []),
        remappings=[("detections", LaunchConfiguration("detections")),
                    ("camera_info", LaunchConfiguration("camera_info")), ("colors", LaunchConfiguration("colors"))],
        output="screen",
        respawn=respawn,
        respawn_delay=1.0,
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("detections", default_value="detections", description="the detector's topic"),
        DeclareLaunchArgument("tracking_frame", default_value="odom", description="a fixed frame"),
        DeclareLaunchArgument("mode", default_value="lidar_only",
                              description="lidar_only: 3D detections; camera_only: 2D boxes of a camera"),
        DeclareLaunchArgument("camera_info", default_value="camera_info", description="camera_only: its calibration"),
        DeclareLaunchArgument("colors", default_value="colors", description="camera_only: what people wear, from detector_node"),
        DeclareLaunchArgument("base_frame", default_value="base_link", description="camera_only, approach: the robot, on the ground"),
        DeclareLaunchArgument("approach", default_value="false", description="true: also warn of people who walk towards the robot"),
        DeclareLaunchArgument("rectified", default_value="true",
                              description="camera_only: false if the detector sees the raw image"),
        DeclareLaunchArgument("engine_executable", default_value="robot-perception"),
        DeclareLaunchArgument("params_file", default_value="", description="YAML file with node parameters"),
        DeclareLaunchArgument("respawn", default_value="true", description="start the node again when it ends"),
        OpaqueFunction(function=tracker_node),
    ])
