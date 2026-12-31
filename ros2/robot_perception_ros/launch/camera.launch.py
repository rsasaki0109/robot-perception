"""From the images of a camera to tracked people: starts the person detector and
the tracker node in mode camera_only. `model` is a YOLOX .onnx file. Both nodes
read `params_file`; what is for both, like `cameras`, goes under `/**`."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def detector_node(context):
    params_file = LaunchConfiguration("params_file").perform(context)
    image = LaunchConfiguration("image").perform(context)
    stop = LaunchConfiguration("stop_when_blind").perform(context).lower() in ("true", "1")
    return [Node(
        package="robot_perception_ros",
        executable="detector_node",
        name="person_detector",
        parameters=[{
            "model": ParameterValue(LaunchConfiguration("model"), value_type=str),
            "compressed": ParameterValue(LaunchConfiguration("compressed"), value_type=bool),
            "stop_when_blind": stop,
        }] + ([params_file] if params_file else []),
        remappings=[("image", image), ("image/compressed", image + "/compressed"),
                    ("detections", LaunchConfiguration("detections")), ("colors", LaunchConfiguration("colors"))],
        output="screen",
        respawn=LaunchConfiguration("respawn").perform(context).lower() in ("true", "1"),
        respawn_delay=1.0,
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("model", description="YOLOX .onnx file"),
        DeclareLaunchArgument("image", default_value="image", description="the camera's images"),
        DeclareLaunchArgument("compressed", default_value="false", description="take <image>/compressed instead"),
        DeclareLaunchArgument("detections", default_value="detections", description="between the two nodes"),
        DeclareLaunchArgument("colors", default_value="colors", description="between them, too: what people wear"),
        DeclareLaunchArgument("stop_when_blind", default_value="false",
                              description="true: no tracks while a camera cannot see, so that the robot stops"),
        DeclareLaunchArgument("params_file", default_value="", description="YAML file with node parameters"),
        DeclareLaunchArgument("respawn", default_value="true", description="start a node again when it ends"),
        OpaqueFunction(function=detector_node),
        # Takes the other arguments of tracker.launch.py as well: camera_info, rectified, base_frame, ...
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(Path(__file__).with_name("tracker.launch.py"))),
            # The detector looks at the images itself.
            launch_arguments={"mode": "camera_only", "image": "", "stop_when_blind": "false"}.items()),
    ])
