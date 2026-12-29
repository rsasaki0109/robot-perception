"""The person detector without its network: images in, boxes out."""

import io
import threading
import time

import pytest

np = pytest.importorskip("numpy")
rclpy = pytest.importorskip("rclpy")
pytest.importorskip("vision_msgs")

from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import CompressedImage, Image  # noqa: E402
from vision_msgs.msg import Detection2DArray  # noqa: E402

from robot_perception_ros import images, yolox  # noqa: E402
from robot_perception_ros.camera import read  # noqa: E402
from robot_perception_ros.detector_node import DetectorNode, message_of  # noqa: E402


def image(encoding, pixels, padding=0):
    pixels = np.asarray(pixels, np.uint8)
    rows = np.pad(pixels.reshape(len(pixels), -1), ((0, 0), (0, padding)))
    return Image(height=pixels.shape[0], width=pixels.shape[1], encoding=encoding, step=rows.shape[1],
                 data=rows.tobytes())


def test_every_encoding_gives_rgb():
    red = [[[200, 10, 30]] * 3] * 2
    for encoding, order in (("rgb8", (0, 1, 2)), ("bgr8", (2, 1, 0))):
        for padding in (0, 5):
            found = images.rgb(image(encoding, np.array(red)[..., order], padding))
            assert found.tolist() == red
    alpha = np.full((2, 3, 1), 255)
    assert images.rgb(image("bgra8", np.concatenate([np.array(red)[..., ::-1], alpha], -1))).tolist() == red
    assert images.rgb(image("mono8", np.full((2, 3, 1), 7))).tolist() == [[[7] * 3] * 3] * 2


def test_images_that_cannot_be_read():
    good = image("rgb8", np.zeros((2, 3, 3)))
    good.encoding = "yuv422"
    with pytest.raises(ValueError, match="yuv422"):
        images.rgb(good)
    short = image("rgb8", np.zeros((2, 3, 3)))
    short.height = 3
    with pytest.raises(ValueError, match="3x3"):
        images.rgb(short)


def test_compressed_image():
    pillow = pytest.importorskip("PIL.Image")
    data = io.BytesIO()
    pillow.fromarray(np.full((4, 6, 3), (200, 10, 30), np.uint8)).save(data, "PNG")
    assert images.rgb_of_file(data.getvalue())[0, 0].tolist() == [200, 10, 30]
    with pytest.raises(ValueError, match="readable"):
        images.rgb_of_file(b"no image")


def test_the_tracker_node_reads_the_boxes():
    from rclpy.serialization import serialize_message

    header = image("rgb8", np.zeros((1, 1, 3))).header
    header.stamp.sec, header.frame_id = 5, "optical"
    found = read(serialize_message(message_of(header, [(0, (10.0, 20.0, 30.0, 80.0), 0.75)])))
    item, = found.items
    assert (found.stamp_ns, found.frame_id) == (5_000_000_000, "optical")
    assert item[0] == "person" and item[1] == 0.75
    assert (20.0, 50.0) in item and (20.0, 60.0) in item


def test_raw_output_of_the_network():
    cells, strides = yolox.grid(64, 64)
    output = np.zeros((len(cells), 85))
    k = int(np.flatnonzero((strides[:, 0] == 8) & (cells == [3, 2]).all(1))[0])
    output[k, :6] = [0.5, 0.5, np.log(2), np.log(4), 0.9, 1.0]
    (index, box, score), = yolox.decode(output, (64, 64), 2.0, 0.3, 0.6)
    assert (index, round(score, 3)) == (0, 0.9)
    np.testing.assert_allclose(box, [10, 2, 18, 18])


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def test_needs_a_model_and_known_classes(ros):
    with pytest.raises(ValueError, match="model"):
        DetectorNode()
    with pytest.raises(ValueError, match="unicorn"):
        DetectorNode(parameter_overrides=[Parameter("classes", value=["unicorn"])])


def test_two_cameras_and_a_detector_that_is_too_slow(ros):
    """Images of 50 a second to a detector for 10: it takes the newest, and both cameras get their turn."""
    def slow(pixels):
        time.sleep(0.05)
        return [(0, (1.0, 2.0, 3.0, 8.0), 0.5)] if pixels[0, 0, 0] else []

    node = DetectorNode(slow, parameter_overrides=[Parameter("cameras", value=["left", "right"])])
    other = rclpy.create_node("camera_driver")
    got = {"left": [], "right": []}
    late = []
    publishers = {}
    for name in got:
        def keep(message, name=name):
            sent = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
            late.append(other.get_clock().now().nanoseconds * 1e-9 - sent)
            got[name].append(message)
        other.create_subscription(Detection2DArray, name + "/detections", keep, 10)
        publishers[name] = other.create_publisher(Image, name + "/image", 10)
    executors = [SingleThreadedExecutor(), SingleThreadedExecutor()]
    for executor, one in zip(executors, (node, other)):
        executor.add_node(one)
    threads = [threading.Thread(target=executor.spin, daemon=True) for executor in executors]
    for thread in threads:
        thread.start()
    try:
        until = time.monotonic() + 15
        while time.monotonic() < until and min(len(m) for m in got.values()) < 12:
            for name, publisher in publishers.items():
                message = image("rgb8", np.full((4, 6, 3), 255 if name == "left" else 0))
                message.header.stamp, message.header.frame_id = other.get_clock().now().to_msg(), name
                publisher.publish(message)
            time.sleep(0.02)
    finally:
        for executor in executors:
            executor.shutdown()
        for thread in threads:
            thread.join(5)
        node.destroy_node()
        other.destroy_node()
    assert min(len(m) for m in got.values()) >= 12
    assert all(m.header.frame_id == name for name, ms in got.items() for m in ms)
    assert all(len(m.detections) == 1 for m in got["left"])
    assert all(m.detections == [] for m in got["right"]), "an empty image is reported, too"
    assert sorted(late)[len(late) // 2] < 0.4


def test_subscribes_the_way_the_camera_publishes(ros):
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    node, camera = DetectorNode(lambda pixels: []), rclpy.create_node("camera_driver")
    try:
        for wanted in (ReliabilityPolicy.RELIABLE, ReliabilityPolicy.BEST_EFFORT, ReliabilityPolicy.RELIABLE):
            publisher = camera.create_publisher(Image, "image", QoSProfile(depth=1, reliability=wanted))
            until = time.monotonic() + 10
            while time.monotonic() < until and node.inputs["image"][2] != wanted:
                rclpy.spin_once(node, timeout_sec=0.1)
            assert node.inputs["image"][2] == wanted
            camera.destroy_publisher(publisher)
    finally:
        node.destroy_node()
        camera.destroy_node()
