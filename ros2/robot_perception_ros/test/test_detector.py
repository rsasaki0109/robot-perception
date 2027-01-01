"""The person detector without its network: images in, boxes out."""

import io
import os
import sys
import threading
import time
from concurrent.futures import Future

import pytest

np = pytest.importorskip("numpy")
rclpy = pytest.importorskip("rclpy")
pytest.importorskip("vision_msgs")

from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import CompressedImage, Image  # noqa: E402
from vision_msgs.msg import Detection2DArray  # noqa: E402

from robot_perception_ros import check, check_camera, colors, images, lens, yolox  # noqa: E402
from robot_perception_ros.camera import Source, read  # noqa: E402
from robot_perception_ros.detector_node import DetectorNode, colors_of, message_of  # noqa: E402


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


def test_compressed_image(monkeypatch):
    pillow = pytest.importorskip("PIL.Image")
    data = io.BytesIO()
    pillow.fromarray(np.full((4, 6, 3), (200, 10, 30), np.uint8)).save(data, "PNG")
    assert images.rgb_of_file(data.getvalue())[0, 0].tolist() == [200, 10, 30]
    with pytest.raises(ValueError, match="readable"):
        images.rgb_of_file(b"no image")
    monkeypatch.setattr(pillow, "MAX_IMAGE_PIXELS", 10)  # more than twice as many are an error of its own
    with pytest.raises(ValueError, match="readable"):
        images.rgb_of_file(data.getvalue())


def test_the_tracker_node_reads_the_boxes():
    from rclpy.serialization import serialize_message

    header = image("rgb8", np.zeros((1, 1, 3))).header
    header.stamp.sec, header.frame_id = 5, "optical"
    found = read(serialize_message(message_of(header, [(0, (10.0, 20.0, 30.0, 80.0), 0.75)])))
    item, = found.items
    assert (found.stamp_ns, found.frame_id) == (5_000_000_000, "optical")
    assert item[0] == "person" and item[1] == 0.75
    assert (20.0, 50.0) in item and (20.0, 60.0) in item


def dressed(chest, legs):
    """60 x 100 pixels of gray with somebody in the middle, and their box."""
    pixels = np.full((100, 60, 3), 128, np.uint8)
    pixels[10:50, 20:40], pixels[50:90, 20:40] = chest, legs
    return pixels, (18.0, 4.0, 42.0, 96.0)


def test_colors_tell_people_apart():
    def row(chest, legs, light=1.0):
        pixels, box = dressed(chest, legs)
        values = colors.describe((pixels * light).astype(np.uint8), [box])[0].astype(float)
        return values / np.linalg.norm(values)

    red, blue, dark = (200, 30, 30), (40, 60, 200), (30, 30, 35)
    same, other, swapped = row(red, dark, 0.85), row(blue, dark), row(dark, red)
    assert row(red, dark) @ same > 0.75
    assert row(red, dark) @ other < 0.65
    assert row(red, dark) @ swapped < 0.3


def test_colors_of_boxes_at_the_border():
    pixels, _ = dressed((200, 30, 30), (0, 0, 0))
    rows = colors.describe(pixels, [(-20.0, -5.0, 3.0, 300.0), (59.5, 0.0, 60.0, 0.5)])
    assert rows.shape == (2, colors.LENGTH) and rows.any(1).all()
    assert colors.describe(pixels, []).shape == (0, colors.LENGTH)


def test_the_tracker_node_reads_the_colors():
    pixels, box = dressed((200, 30, 30), (0, 0, 0))
    header = image("rgb8", np.zeros((1, 1, 3))).header
    header.stamp.sec = 5
    source = Source("", 2)
    source.colors_arrive(colors_of(header, pixels, [(0, box, 0.9), (0, (0.0, 0.0, 9.0, 40.0), 0.5)]))
    rows = source.colors_of(5_000_000_000, 2)
    assert list(rows[0]) == colors.describe(pixels, [box])[0].tolist() and rows[1] != rows[0]
    # Another time, or not one row for each box: better none than those of somebody else.
    assert source.colors_of(5_100_000_000, 2) == [None, None]
    assert source.colors_of(5_000_000_000, 1) == [None]
    broken = image("mono8", np.zeros((2, 4, 1)))
    broken.data = broken.data[:5]
    source.colors_arrive(broken)
    assert len(source.colors) == 1


def test_raw_output_of_the_network():
    cells, strides = yolox.grid(64, 64)
    output = np.zeros((len(cells), 85))
    k = int(np.flatnonzero((strides[:, 0] == 8) & (cells == [3, 2]).all(1))[0])
    output[k, :6] = [0.5, 0.5, np.log(2), np.log(4), 0.9, 1.0]
    (index, box, score), = yolox.decode(output, (64, 64), 2.0, 0.3, 0.6)
    assert (index, round(score, 3)) == (0, 0.9)
    np.testing.assert_allclose(box, [10, 2, 18, 18])


def scene(seed=0, light=1.0, add=0.0, blur=0):
    """640 x 480 pixels of boxes in all brightnesses, with the noise of a camera."""
    r = np.random.default_rng(7)
    pixels = np.full((480, 640), 120.0)
    for _ in range(250):
        x, y, w, h = r.integers(0, 600), r.integers(0, 440), r.integers(10, 120), r.integers(10, 90)
        pixels[y:y + h, x:x + w] = r.uniform(10, 245)
    for _ in range(3 if blur else 0):
        for axis in (0, 1):
            pixels = sum(np.roll(pixels, k, axis) for k in range(-blur, blur + 1)) / (2 * blur + 1)
    pixels = pixels * light + add + np.random.default_rng(seed).normal(0, 1.5, pixels.shape)
    return np.repeat(np.clip(pixels, 0, 255).astype(np.uint8)[..., None], 3, 2)


def taped(seed):
    pixels = scene(seed)
    pixels[:, :380] = scene(seed, 0.0, 90.0)[:, :380]
    return pixels


@pytest.mark.parametrize("wrong, make", [
    (None, scene), (None, lambda k: scene(k, 0.4)), (None, lambda k: scene(k, 0.5, 120.0)), (None, lambda k: scene(k, blur=1)),
    ("dark", lambda k: scene(k, 0.0, 3.0)), ("bright", lambda k: scene(k, 1.0, 250.0)), ("covered", taped),
    ("blurred", lambda k: scene(k, blur=10)), ("frozen", lambda k: scene(0)),
    (None, lambda k: np.zeros((4, 6, 3), np.uint8) + k)])  # too small to tell
def test_images_that_show_nothing(wrong, make):
    watch = lens.Watch()
    moment = 9 if wrong in ("dark", "bright") else 29  # sooner when there is nothing in the image at all
    for k in range(moment):
        watch.add(make(k), 0.1 * k)
        assert watch.wrong() is None, "only for a moment"
    for k in range(moment, moment + 3):
        watch.add(make(k), 0.1 * k)
    assert watch.wrong() == wrong
    for k in range(moment + 3, 40):
        watch.add(make(k), 0.1 * k)
    assert watch.wrong() == wrong
    for k in range(40, 50):  # good again
        watch.add(scene(k), 0.1 * k)
    assert watch.wrong() is None


def test_somebody_who_walks_past_the_lens_is_no_fault():
    watch = lens.Watch()
    for k in range(100):
        watch.add(taped(k) if k % 40 < 20 else scene(k), 0.1 * k)
        assert watch.wrong() is None
    watch = lens.Watch()
    for k in range(100):  # so close that nothing else is seen
        watch.add(scene(k, 0.0, 90.0) if k % 20 < 6 else scene(k), 0.1 * k)
        assert watch.wrong() is None


def driving(k, spot=None, body=False):
    """`scene` k steps further, with something opaque on the lens, or the robot's own body at the lower edge."""
    pixels = np.roll(scene(k), (17 * k, 53 * k), (0, 1))
    if spot:
        x, y, radius, grey = spot
        rows, columns = np.ogrid[:480, :640]
        pixels[np.hypot(rows - y, columns - x) < radius] = grey
    if body:
        pixels[400:] = 90
    return pixels


@pytest.mark.parametrize("spot, says", [
    (None, None), ((500, 120, 25, 60), "upper right"), ((320, 240, 40, 130), "middle centre"), ((150, 370, 20, 200), "lower left")])
def test_dirt_on_a_part_of_the_lens(spot, says):
    spots, now = lens.Spots(), 0.0
    for k in range(lens.SPOT_IMAGES + 5):
        for _ in range(2):  # the second one is too soon
            spots.add(driving(k, spot, body=not spot), now)
            now += 0.6
        assert not (spots.found and k < lens.SPOT_IMAGES - 1)
    assert bool(spots.found) == bool(says) and (says or "") in str(spots)
    if spot:
        assert abs(spots.found[0] * 640 - spot[0]) < spot[2] and abs(spots.found[1] * 480 - spot[1]) < spot[2]
        for k in range(lens.SPOT_IMAGES):  # wiped off
            spots.add(driving(k), now + 1.1 * k)
        assert not spots.found


def test_a_robot_that_stands_learns_nothing_about_dirt():
    spots = lens.Spots()
    for k in range(200):
        spots.add(scene(k), 1.1 * k)
    assert sum(images for images, _, _ in spots.blocks) == 1 and not spots.found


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


def test_stops_the_detections_while_a_camera_is_blind(ros):
    """Those of the other camera, too: without tracks the robot stops."""
    with pytest.raises(ValueError, match="check_images"):
        DetectorNode(list, parameter_overrides=[Parameter("stop_when_blind", value=True), Parameter("check_images", value=False)])
    node = DetectorNode(lambda pixels: [], parameter_overrides=[
        Parameter("cameras", value=["left", "right"]), Parameter("stop_when_blind", value=True)])
    node.times = None  # nothing to measure with this clock
    clock = [100.0]

    class Out:
        def __init__(self):
            self.count = 0

        def publish(self, _):
            self.count += 1

    outs = Out(), Out()

    def show(right, seconds):
        """How many detections came of each camera."""
        before = [out.count for out in outs]
        for k in range(round(10 * seconds)):
            clock[0] += 0.1
            for view, out, make in zip(node.views, outs, (scene, right)):
                if make:
                    node.keep(image("rgb8", make(int(clock[0] * 10 + 0.5))), view, out, None)
                    node.look_at_next()
                    if node.busy:
                        node.publish_found()
        return [out.count - n for out, n in zip(outs, before)]

    from unittest import mock
    try:
        with mock.patch("robot_perception_ros.views.time.monotonic", lambda: clock[0]):
            assert show(None, 1) == [0, 0], "the other camera has not started"
            assert 33 <= min(show(scene, 4)) <= 36, "once they have seen well for 0.5 s"
            covered = show(taped, 10)
            assert 25 <= covered[0] <= 32 and 25 <= covered[1] <= 32, "goes on for 3 s"
            assert min(show(scene, 4)) >= 32
            covered = show(lambda k: scene(k, 0.0, 90.0), 5)
            assert 7 <= covered[0] <= 11 and 7 <= covered[1] <= 11, "nothing in the image at all: for 1 s"
            assert show(lambda k: scene(k, 0.0, 90.0), 2) == [0, 0]
            assert min(show(scene, 2)) >= 12, "goes on by itself"
            node.views[0].spots.found = 0.1, 0.1, 0.05
            assert min(show(scene, 4)) >= 30, "a spot does not stop them"
            assert show(None, 5)[0] <= 11, "no images for 1 s"
    finally:
        node.destroy_node()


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


@pytest.mark.parametrize("seconds", [0.1, 0.2, 0.4])
def test_a_slow_network_does_not_make_cameras_blind(ros, seconds):
    """Three cameras, 10 images a second each, and a network that takes `seconds`: only a cover stops the detections."""
    from unittest import mock

    clock, ready = [100.0], []  # ready: (when, result)

    class Worker:
        def submit(self, *_):
            ready.append((clock[0] + seconds - 1e-6, Future()))
            return ready[-1][1]

        def shutdown(self):
            pass

    node = DetectorNode(list, parameter_overrides=[
        Parameter("cameras", value=["a", "b", "c"]), Parameter("stop_when_blind", value=True)])
    node.worker, out = Worker(), mock.Mock()

    def run(until, last=scene, every=1):
        """How many detections, and how long after the first image the last ones came. Of `last`, one in `every` arrives."""
        begin, count, end = clock[0], out.publish.call_count, 0.0
        for k in range(round(10 * until)):
            clock[0] += 0.1
            for view, make in zip(node.views, (scene, scene, last if k % every == 0 else None)):
                if make:
                    node.keep(image("rgb8", make(int(clock[0] * 10 + 0.5))), view, out, None)
            before = out.publish.call_count
            if ready and ready[0][0] <= clock[0]:
                ready.pop(0)[1].set_result((None, None))
            node.go_on()
            end = clock[0] - begin if out.publish.call_count > before else end
        return out.publish.call_count - count, end

    try:
        with mock.patch("robot_perception_ros.views.time.monotonic", lambda: clock[0]):
            run(3)
            assert run(10)[0] >= 0.9 * 10 / seconds
            assert run(10, every=5)[0] >= 0.9 * 10 / seconds, "most images of a camera get lost"
            assert run(6, lambda k: scene(k, 0.0, 3.0))[1] <= 1.2, "covered"
            assert run(3)[1] > 2.5, "goes on by itself"
            assert run(6, None)[1] <= 1.1, "one camera stops"
    finally:
        node.destroy_node()


def test_images_are_taken_while_the_network_runs(ros):
    """Else they get lost, and the camera seems to be silent."""
    go_on, nice = threading.Event(), []

    def network(pixels):
        nice.append(os.getpriority(os.PRIO_PROCESS, threading.get_native_id()))
        return [] if go_on.wait(20) else None

    node = DetectorNode(network, parameter_overrides=[
        Parameter("cameras", value=["a", "b", "c"]), Parameter("stop_when_blind", value=True)])
    other = rclpy.create_node("camera_driver")
    publishers = [other.create_publisher(Image, name + "/image", 10) for name in "abc"]
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    taken = lambda: min(len(view.watch.history) for view in node.views)  # noqa: E731

    def send(until):
        end = time.monotonic() + 15
        while time.monotonic() < end and not until():
            for publisher in publishers:
                publisher.publish(image("rgb8", scene()))
            for _ in range(10):
                executor.spin_once(timeout_sec=0.01)
        return until()

    try:
        assert send(lambda: node.busy)
        busy = node.busy
        assert send(lambda: taken() >= 5) and node.busy is busy
        if sys.platform == "linux":
            own = os.getpriority(os.PRIO_PROCESS, 0)
            assert nice == [min(19, own + 5)], "only the network steps back"
        go_on.set()
        assert send(lambda: node.busy is not busy)
    finally:
        go_on.set()
        executor.shutdown()
        node.destroy_node()
        other.destroy_node()


def test_an_error_of_the_network_ends_the_node(ros):
    def broken(pixels):
        raise RuntimeError("no such layer")

    node = DetectorNode(broken)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        node.keep(image("rgb8", scene()), node.views[0], node.create_publisher(Detection2DArray, "out", 1), None)
        with pytest.raises(RuntimeError, match="no such layer"):
            for _ in range(100):
                executor.spin_once(timeout_sec=0.1)
    finally:
        executor.shutdown()
        node.destroy_node()


def test_cameras_take_turns_whatever_comes_first(ros):
    looks = []
    node = DetectorNode(lambda pixels: looks.append(int(pixels[0, 0, 0])) or [], parameter_overrides=[
        Parameter("cameras", value=["a", "b", "c"]), Parameter("check_images", value=False)])
    try:
        def come(camera, value):
            node.keep(image("rgb8", np.full((4, 6, 3), value)), node.views[camera], node.create_publisher(Detection2DArray, "out", 1), None)

        def look():
            node.look_at_next()
            if node.busy:
                node.publish_found()

        for k in range(1, 5):  # While it looks at one, new ones come, the first camera's always first.
            for camera in range(3):
                come(camera, 10 * k + camera)
            look()
        assert looks == [10, 21, 32, 40]
        look()
        assert looks[-1] == 41
        come(0, 50)  # A camera that sends nothing holds up nobody.
        look()
        look()
        look()
        assert looks[5:] == [42, 50]
    finally:
        node.destroy_node()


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


def test_a_covered_camera_is_named(ros):
    """In /diagnostics, and by check_camera."""
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus

    node = DetectorNode(lambda pixels: [], parameter_overrides=[Parameter("cameras", value=["left", "right"])])
    camera, command, said = rclpy.create_node("camera_driver"), check_camera.CheckNode(), {}
    command.tracker, command.seen = ("tracker", "/"), check.Seen(1.0, boxes=[check.Boxes("/left/detections"), check.Boxes("/right/detections")])
    camera.create_subscription(DiagnosticArray, "/diagnostics", lambda m: (command.on_diagnostics(m), said.update(
        {s.name: (s.level, s.message) for s in m.status})), 10)
    publishers = {name: camera.create_publisher(Image, name + "/image", 1) for name in ("left", "right")}
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(camera)
    try:
        begin, k = time.monotonic(), 0
        while time.monotonic() < begin + 20 and "covered" not in said.get("person_detector: right image", ("", ""))[1]:
            for name, pixels in (("left", scene(k)), ("right", taped(k))):
                publishers[name].publish(image("rgb8", pixels))
            k += 1
            until = time.monotonic() + 0.1
            while time.monotonic() < until:
                executor.spin_once(timeout_sec=0.02)
    finally:
        executor.shutdown()
        for one in (node, camera, command):
            one.destroy_node()
    assert said["person_detector: left image"] == (DiagnosticStatus.OK, "ok")
    assert said["person_detector: right image"] == (DiagnosticStatus.WARN, lens.SAYS["covered"])
    left, right = command.seen.boxes
    assert left.looks == (False, "ok") and right.looks == (True, lens.SAYS["covered"])


def test_the_boxes_of_another_detector_pass_while_every_camera_sees(ros):
    """image_check_node, with two cameras of which one gets covered."""
    from diagnostic_msgs.msg import DiagnosticArray

    from robot_perception_ros.image_check_node import ImageCheckNode

    node = ImageCheckNode(parameter_overrides=[Parameter("cameras", value=["left", "right"]), Parameter("stop_when_blind", value=True)])
    robot, got, said, blind = rclpy.create_node("robot"), {"left": [], "right": []}, {}, []
    robot.create_subscription(DiagnosticArray, "/diagnostics", lambda m: said.update({s.name: s.message for s in m.status}), 10)
    cameras = {name: robot.create_publisher(Image, name + "/image", 1) for name in got}
    detectors = {name: robot.create_publisher(Detection2DArray, name + "/detections_in", 10) for name in got}
    for name in got:
        robot.create_subscription(Detection2DArray, name + "/detections", got[name].append, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(robot)
    k = [0]

    def run(right, until, seconds=15.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            k[0] += 1
            for name, pixels in (("left", scene(k[0])), ("right", right(k[0]))):
                cameras[name].publish(image("rgb8", pixels))
                message = message_of(image("rgb8", pixels).header, [(0, (1.0, 2.0, 3.0, 8.0), 0.5)])
                message.header.stamp.sec, message.header.frame_id = k[0], name
                detectors[name].publish(message)
            again = time.monotonic() + 0.1
            while time.monotonic() < again:
                executor.spin_once(timeout_sec=0.02)
        return until()

    try:
        assert run(scene, lambda: min(map(len, got.values())) >= 10)
        for name, messages in got.items():
            last = messages[-1]
            assert last.header.frame_id == name and last.detections[0].bbox.size_y == 6.0
        covered = lambda k: scene(k, 0.0, 90.0)  # noqa: E731
        assert run(covered, lambda: node.blind == ["right"] and "covered" in said.get("image_check: right image", ""))
        assert "right cannot see" in said["image_check: left image"]
        blind = [len(messages) for messages in got.values()]
        run(covered, lambda: False, 1.0)
        assert [len(messages) for messages in got.values()] == blind
        assert run(scene, lambda: min(len(m) - n for m, n in zip(got.values(), blind)) >= 5)
    finally:
        executor.shutdown()
        node.destroy_node()
        robot.destroy_node()


def test_only_warns_by_default(ros):
    from robot_perception_ros.image_check_node import ImageCheckNode

    node = ImageCheckNode(parameter_overrides=[Parameter("cameras", value=["left"])])
    try:
        assert node.count_publishers("left/detections") == 0 == node.count_subscribers("left/detections_in")
        assert node.views[0].detections == "/left/detections", "by which check_camera knows whose image it is"
        good = image("rgb8", scene())
        for _ in range(5):  # faster than needed
            node.look(good, node.views[0])
        assert len(node.views[0].watch.history) == 1
        published = []
        node.diagnostics_pub, real = type("Out", (), {"publish": lambda self, message: published.append(message.status[0])})(), node.diagnostics_pub
        node.publish_diagnostics()
        node.views[0].spots.found = 0.1, 0.1, 0.05
        node.publish_diagnostics()
        node.diagnostics_pub = real
        assert published[0].message == "ok" and "upper left" in published[1].message
    finally:
        node.destroy_node()


@pytest.mark.parametrize("gap", [0.5, 1.2, 1.9, 5.0])
@pytest.mark.parametrize("before", [10, 15])
def test_a_covered_camera_stays_covered_over_a_gap(gap, before):
    """Few or no images in the last second do not show that it sees again. A good one does, after the usual time."""
    watch, now, covered = lens.Watch(), 0.0, scene(0, 0.0, 90.0)
    for k in range(20):
        now += 0.1
        watch.add(scene(k), now)
    for _ in range(before):
        now += 0.1
        watch.add(covered, now)
    assert watch.wrong() == "covered"
    now += gap
    for _ in range(12):
        watch.add(covered, now)
        assert watch.wrong(), f"at {now:.1f} s"
        now += 0.1
    for k in range(35):
        watch.add(scene(k), now)
        now += 0.1
    assert watch.wrong() is None
