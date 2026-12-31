"""Starts the tracker node. Remap `detections` to your detector's topic; other
parameters go into a YAML file given as `params_file`. A node that ends is started
again after a second (not after Ctrl-C), unless `respawn:=false`.

With `points`, the LiDAR's clouds, lidar_check_node tells when it is covered; with
`stop_when_blind:=true` the detections go through that node, and the robot stops with the Nav2 layer."""

import time

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

CHECKED = "lidar_check/detections"


def tracker_node(context):
    def text(name):
        return LaunchConfiguration(name).perform(context)

    def yes(name):
        return text(name).lower() in ("true", "1")

    params_file, respawn, detections = text("params_file"), yes("respawn"), text("detections")
    points, stop, nodes = text("points"), yes("stop_when_blind"), []
    # Rather no start than a robot that does not stop.
    if text("mode") == "camera_only":
        if points or stop:
            raise RuntimeError("`points` and `stop_when_blind` are for a LiDAR; for a camera see detector_node and image_check_node")
    elif stop and not points:
        raise RuntimeError("`stop_when_blind` needs `points`, the topic of the LiDAR's clouds")
    if points:
        nodes.append(Node(
            package="robot_perception_ros", executable="lidar_check_node", name="lidar_check",
            # Not from the file: the topics below depend on it.
            parameters=([params_file] if params_file else []) + [{"stop_when_blind": stop}],
            remappings=[("points", points), ("detections_in", detections), ("detections", CHECKED)],
            output="screen", respawn=respawn, respawn_delay=1.0))
        if stop:
            detections = CHECKED
    if yes("approach"):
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
        remappings=[("detections", detections),
                    ("camera_info", LaunchConfiguration("camera_info")), ("colors", LaunchConfiguration("colors"))],
        output="screen",
        respawn=respawn,
        respawn_delay=1.0,
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("detections", default_value="detections", description="the detector's topic"),
        DeclareLaunchArgument("points", default_value="", description="the LiDAR's point clouds: also tell when it is covered"),
        DeclareLaunchArgument("stop_when_blind", default_value="false",
                              description="true, with points: no tracks while the LiDAR is covered, so that the robot stops"),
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
        DeclareLaunchArgument("respawn", default_value="true", description="start a node again when it ends"),
        OpaqueFunction(function=tracker_node),
    ])
