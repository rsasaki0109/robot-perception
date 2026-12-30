"""Whether a LiDAR sees in every direction: cloud.py, and lidar_check_node with ROS."""

import time

import numpy as np
import pytest

from robot_perception_ros import cloud


def scan(covered=0.0, at=0.0, near=None, rings=16, columns=1024):
    """Points (3, rings * columns) of a LiDAR 1 m above the ground among walls; a part `covered` degrees wide
    around `at` has none, or some that are `near`."""
    angle, up = np.meshgrid(np.radians(np.arange(columns) * 360 / columns), np.radians(np.linspace(-20, 10, rings)))
    distance = np.where(up < -0.1, 1.0 / np.maximum(np.sin(-up), 0.1), 8.0)
    hidden = np.abs((np.degrees(angle) - at + 180) % 360 - 180) < covered / 2
    distance = np.where(hidden, np.nan if near is None else near, distance)
    with np.errstate(invalid="ignore"):  # inf * 0
        return np.stack([distance * np.cos(up) * np.cos(angle), distance * np.cos(up) * np.sin(angle),
                         distance * np.sin(up)]).reshape(3, -1).astype(np.float32)


def watch(*parts, state=None, begin=0.0, **options):
    """Looks at (seconds, points) at 10 Hz and returns the Watch and since when it is blind."""
    state, now, blind = state or cloud.Watch(**options), begin, None
    for seconds, points in parts:
        counts = cloud.directions(points, 0.5)
        for _ in range(round(seconds * 10)):
            state.add(counts, now)
            blind = (blind or now) if state.blind.any() else None
            now += 0.1
    return state, blind


@pytest.mark.parametrize("near", [None, 0.1, np.inf])
@pytest.mark.parametrize("at, side", [(0, "ahead"), (90, "left"), (180, "behind"), (-90, "right")])
def test_a_covered_side_is_found_after_a_second(near, at, side):
    state, blind = watch((3.0, scan()), (2.0, scan(90, at, near)))
    assert blind == pytest.approx(4.0, abs=0.11) and side in state.says()


def test_it_ends_with_the_cover_however_long_that_lasts():
    state, blind = watch((3.0, scan()), (200.0, scan(120)))
    assert blind == pytest.approx(4.0, abs=0.11) and state.share < 0.01
    state, blind = watch((0.1, scan()), state=state, begin=203.0)
    assert blind is None and state.says() == "" and state.share > 0.9


def test_everything_covered_also_from_the_start():
    for parts in ([(3.0, scan()), (2.0, scan(400))], [(2.0, scan(400))]):
        state, _ = watch(*parts)
        assert "in any direction" in state.says()


def test_short_or_narrow_or_thin_ones_do_not_count():
    assert watch((3.0, scan()), (0.9, scan(90)))[1] is None
    assert watch((3.0, scan()), (3.0, scan(20)))[1] is None
    half = scan()
    half[:, ::2] = np.nan
    assert watch((3.0, scan()), (3.0, half))[1] is None


def test_what_is_ignored():
    mast = scan(60, 180)
    assert "`ignore`" in watch((3.0, mast))[0].says()
    assert watch((3.0, mast), ignore=["150:-150"])[1] is None
    # A cover next to the mast, which alone would be too narrow.
    assert watch((3.0, mast), (3.0, scan(100, 180)), ignore=["150:-150"])[1] is not None
    for wrong in ("left", "10", "1:2:3"):
        with pytest.raises(ValueError, match="from:to"):
            cloud.Watch([wrong])
    with pytest.raises(ValueError, match="no direction"):
        cloud.Watch(["0:360"])


def message(points, height=1, padding=0, big=False, kind=None):
    from sensor_msgs.msg import PointCloud2, PointField
    order = ">f4" if big else "<f4"
    values = np.zeros((4, points.shape[1]), order)
    values[:3] = points
    rows = values.T.reshape(height, -1)
    data = b"".join(row.tobytes() + bytes(padding) for row in rows)
    out = PointCloud2(height=height, width=points.shape[1] // height, point_step=16, is_bigendian=big, data=data)
    out.row_step = 16 * out.width + padding
    out.header.frame_id = "lidar"
    out.fields = [PointField(name=n, offset=4 * k, datatype=kind or PointField.FLOAT32, count=1) for k, n in enumerate("xyz")]
    return out


def test_the_layouts_of_clouds():
    pytest.importorskip("sensor_msgs")
    points = scan()
    for options in ({}, {"height": 16}, {"height": 16, "padding": 8}, {"big": True}):
        np.testing.assert_array_equal(cloud.positions(message(points, **options)), points)
    many = cloud.positions(message(scan(rings=128)))
    assert cloud.POINTS / 2 < many.shape[1] < 2 * cloud.POINTS and cloud.directions(many, 0.5).min() > 300
    assert cloud.positions(message(points[:, :0])).shape == (3, 0)
    short = message(points)
    short.width += 1
    no_z = message(points)
    no_z.fields = no_z.fields[:2]
    for wrong in (short, no_z):
        with pytest.raises(ValueError, match="a cloud"):
            cloud.positions(wrong)


def test_detections_pass_while_the_lidar_sees():
    rclpy = pytest.importorskip("rclpy")
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import PointCloud2
    from vision_msgs.msg import Detection3D, Detection3DArray

    from robot_perception_ros.lidar_check_node import LidarCheckNode

    rclpy.init()
    node = LidarCheckNode(parameter_overrides=[Parameter("stop_when_blind", value=True)])
    robot, got, said = rclpy.create_node("robot"), [], {}
    robot.create_subscription(DiagnosticArray, "/diagnostics", lambda m: said.update({s.name: s.message for s in m.status}), 10)
    robot.create_subscription(Detection3DArray, "detections", got.append, 10)
    clouds = robot.create_publisher(PointCloud2, "points", 1)
    detector = robot.create_publisher(Detection3DArray, "detections_in", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(robot)

    def run(cloud_message, until, seconds=15.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            if cloud_message is not None:
                clouds.publish(cloud_message)
            boxes = Detection3DArray(detections=[Detection3D(id="7")])
            boxes.header.frame_id = "lidar"
            detector.publish(boxes)
            again = time.monotonic() + 0.1
            while time.monotonic() < again:
                executor.spin_once(timeout_sec=0.02)
        return until()

    name, free = "lidar_check: points", message(scan())
    try:
        assert run(None, lambda: said.get(name) == "no cloud yet") and not got
        assert run(free, lambda: len(got) >= 10 and said[name] == "ok")
        assert got[-1].header.frame_id == "lidar" and got[-1].detections[0].id == "7"
        for bad, text in ((message(scan(90, 90)), "(left)"), (None, "no cloud for"), (message(scan(), kind=99), "not used")):
            assert run(bad, lambda: node.blind and text in said[name]), text
            count = len(got)
            run(bad, lambda: False, 0.5)
            assert len(got) == count
            assert run(free, lambda: len(got) >= count + 5 and said[name] == "ok")
    finally:
        executor.shutdown()
        node.destroy_node()
        robot.destroy_node()
        rclpy.shutdown()
