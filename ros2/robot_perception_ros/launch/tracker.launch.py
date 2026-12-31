"""Starts the tracker node. Remap `detections` to your detector's topic; other
parameters go into a YAML file given as `params_file`. A node that ends is started
again after a second (not after Ctrl-C), unless `respawn:=false`.

With `points`, the LiDAR's clouds, or `image`, those of the camera, lidar_check_node or image_check_node tells
when it cannot see; with `stop_when_blind:=true` the detections go through that node, and the robot stops with
the Nav2 layer. Several `cameras` are taken from the file; their images come from <name>/image."""

import time
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.logging import launch_config
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def cameras(path):
    """The names of several cameras in a parameter file."""
    found = []

    def walk(part):
        for key, value in part.items() if isinstance(part, dict) else ():
            if key == "ros__parameters" and isinstance(value, dict):
                names = [name for name in value.get("cameras") or [] if name]
                if names and names not in found:
                    found.append(names)
            else:
                walk(value)

    walk(yaml.safe_load(Path(path).read_text()))
    if len(found) > 1:
        raise RuntimeError(f"different `cameras` in {path}: {found}")
    return found[0] if found else []


def tracker_node(context):
    def text(name):
        return LaunchConfiguration(name).perform(context)

    def yes(name):
        return text(name).lower() in ("true", "1")

    params_file, respawn, stop = text("params_file"), yes("respawn"), yes("stop_when_blind")
    file, nodes, detections = [params_file] if params_file else [], [], [("detections", text("detections"))]
    camera = text("mode") == "camera_only"
    seen, other = ("image", "points") if camera else ("points", "image")
    # Rather no start than a robot that does not stop.
    if text(other):
        raise RuntimeError(f"`{other}` is not for mode {text('mode')}, which takes `{seen}`")
    names = cameras(params_file) if camera and params_file else []
    if stop and not text(seen) and not names:
        raise RuntimeError(f"`stop_when_blind` needs `{seen}`, the topic of the sensor that is checked")
    if text(seen) or stop:
        check = "image_check" if camera else "lidar_check"
        if names:
            inputs = []
            detections = [(f"{name}/detections", f"{name}/detections") for name in names]
        else:
            inputs = [(seen + end, text(seen) + end) for end in (("", "/compressed") if camera else ("",))]
        checked = [(name, name[:-len("detections")] + check + "/detections") for name, _ in detections]
        nodes.append(Node(
            package="robot_perception_ros", executable=check + "_node", name=check,
            # Not from the file: the topics below depend on it.
            parameters=[{"compressed": yes("compressed")}] * camera + file + [{"stop_when_blind": stop}],
            remappings=inputs + [(name + "_in", topic) for name, topic in detections] + checked,
            output="screen", respawn=respawn, respawn_delay=1.0))
        if stop:
            detections = checked
    if yes("approach"):
        nodes.append(Node(
            package="robot_perception_ros", executable="approach_node", name="approach",
            parameters=[{"base_frame": LaunchConfiguration("base_frame")}] + file,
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
            # Of this launch only. With the node's own `stop_when_blind`: what is blind.
            "state_file": launch_config.get_log_file_path(f"blind_direction_{time.monotonic_ns()}.json"),
        }] + file,
        remappings=detections + [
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
                              description="true, with points or image: no tracks while the sensor cannot see, so that the robot stops"),
        DeclareLaunchArgument("image", default_value="", description="camera_only: its images: also tell when it cannot see"),
        DeclareLaunchArgument("compressed", default_value="false", description="with image: take <image>/compressed instead"),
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
