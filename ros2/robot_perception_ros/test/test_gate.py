"""`stop_when_blind` of the check nodes when a cover comes together with another fault, on a simulated clock."""

import pytest

pytest.importorskip("numpy")
rclpy = pytest.importorskip("rclpy")
pytest.importorskip("vision_msgs")

from unittest import mock  # noqa: E402

from rclpy.parameter import Parameter  # noqa: E402
from test_cloud import message, scan  # noqa: E402
from test_detector import image, scene  # noqa: E402

from robot_perception_ros.image_check_node import ImageCheckNode  # noqa: E402
from robot_perception_ros.lidar_check_node import LidarCheckNode  # noqa: E402
from robot_perception_ros.views import Gate  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


class Sensor:
    """A check node with its sensor at 10 Hz."""

    def __init__(self, kind):
        self.kind, self.now, self.k, self.node = kind, 100.0, 0, None
        if kind == "lidar":
            self.data = {"free": [message(scan())], "covered": [message(scan(120, 90))], "bad": [message(scan())]}
            self.data["bad"][0].width += 5
        else:
            self.data = {"free": [image("rgb8", scene(k)) for k in range(5)],
                         "covered": [image("rgb8", scene(k, 0.0, 3.0)) for k in range(5)], "bad": [image("rgb8", scene())]}
            self.data["bad"][0].encoding = "yuv422"
        self.start()

    def start(self):
        self.stop()
        kind = LidarCheckNode if self.kind == "lidar" else ImageCheckNode
        self.node = kind(parameter_overrides=[Parameter("stop_when_blind", value=True)])

    def stop(self):
        if self.node:
            self.node.destroy_node()
        self.node = None

    def run(self, what, seconds):
        """For how many of the detections, 10 a second, the node is open."""
        passed = 0
        for _ in range(round(10 * seconds)):
            self.now += 0.1
            self.k += 1
            with mock.patch("robot_perception_ros.views.time.monotonic", lambda: self.now):
                if what:
                    data = self.data[what][self.k % len(self.data[what])]
                    self.node.look(data, *([] if self.kind == "lidar" else [self.node.views[0]]))
                passed += not self.node.is_blind()
        return passed


@pytest.fixture(params=["lidar", "camera"])
def sensor(request):
    sensor = Sensor(request.param)
    yield sensor
    sensor.stop()


def test_a_cover_alone(sensor):
    assert 23 <= sensor.run("free", 3) <= 26, "once it has seen well for 0.5 s"
    assert 7 <= sensor.run("covered", 5) <= 11
    assert 20 <= sensor.run("free", 3) <= 26


@pytest.mark.parametrize("before", [0.0, 0.5, 0.9, 3.0])
@pytest.mark.parametrize("fault, seconds", [(None, 1.3), (None, 1.9), (None, 5.0), ("bad", 0.3), ("bad", 3.0), ("restart", 0.0)])
def test_a_cover_with_another_fault(sensor, before, fault, seconds):
    """No data, data that cannot be read, or a new node, `before` seconds after the cover came. It is still there afterwards."""
    sensor.run("free", 4)
    sensor.run("covered", before)
    if fault == "restart":
        sensor.start()
    else:
        assert sensor.run(fault, seconds) <= 10
    assert sensor.run("covered", 4) == 0
    assert sensor.run("free", 3) >= 20, "goes on by itself"


def test_a_few_missing_ones_do_not_stop_the_robot(sensor):
    sensor.run("free", 2)
    for _ in range(5):
        assert sensor.run(None, 0.8) == 8 and sensor.run("free", 0.5) == 5


def test_good_data_among_bad_ones_do_not_open_it():
    gate = Gate()
    for k in range(100):
        gate.touch(0.1 * k)
        gate.add(k % 3 > 0, 0.1 * k)
        assert not gate.passes("", 0.1 * k)
