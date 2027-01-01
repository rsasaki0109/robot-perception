"""Nodes that are told to end: quietly, whatever they are doing, but no error of a running node may get lost."""

import signal
from types import SimpleNamespace
from unittest import mock

import pytest

rclpy = pytest.importorskip("rclpy")
from rclpy.node import Node  # noqa: E402

from robot_perception_ros.running import run  # noqa: E402


@pytest.fixture(autouse=True)
def handler():
    before = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, before)
    if rclpy.ok():
        rclpy.shutdown()


def interrupt(*_):
    """What Python does on SIGINT. A real one would also make rclpy shut down a little later, maybe in the next test."""
    handler = signal.getsignal(signal.SIGINT)
    if handler != signal.SIG_IGN:
        handler(signal.SIGINT, None)


def test_told_to_end_while_it_starts():
    def make():
        interrupt()
        pytest.fail("goes on")

    assert run(make) is None and not rclpy.ok()


def test_errors_after_that_are_none():
    def use(node):
        try:
            interrupt()
        except KeyboardInterrupt:  # as C++ code may do in the middle of a message
            raise RuntimeError("unable to convert") from None

    assert run(lambda: Node("ends"), use) is None and not rclpy.ok()


def test_the_second_signal_does_not_interrupt_the_cleanup():
    cleaned = []

    class Slow(Node):
        def destroy_node(self):
            interrupt()
            cleaned.append(True)
            super().destroy_node()

    assert run(lambda: Slow("ends"), interrupt) is None and cleaned == [True]


def test_shut_down_from_outside():
    """By SIGTERM, for example."""
    def use(node):
        rclpy.shutdown()
        node.create_publisher(rclpy.node.Parameter.Type, "nowhere", 1)

    assert run(lambda: Node("ends"), use) is None


def test_an_error_of_a_running_node_is_raised():
    def broken(*_):
        raise RuntimeError("no such layer")

    for make, use in ((broken, rclpy.spin), (lambda: Node("breaks"), broken)):
        with pytest.raises(RuntimeError, match="no such layer"):
            run(make, use)
        assert not rclpy.ok()
        signal.signal(signal.SIGINT, signal.default_int_handler)
    assert run(lambda: Node("works"), lambda node: 3) == 3


@pytest.mark.parametrize("running, shutting_down", [(False, False), (True, True)])
def test_tracks_that_come_while_the_tracker_ends(running, shutting_down):
    from robot_perception_ros.tracker_node import TrackerNode

    lines = []

    def publish(line):
        lines.append(line)
        raise RuntimeError("publisher's context is invalid")

    node = mock.Mock(handle_output=publish, shutting_down=shutting_down, engine_failures=0, restart_engine=False)
    node.context.ok = lambda: running
    TrackerNode.read_engine(node, SimpleNamespace(stdout=["1", "2"], wait=lambda: 0))
    assert lines == ["1", "2"], "else the engine could not end"
    assert not node.output_failed.called, "no error"


def test_the_tracker_ends_when_it_can_publish_nothing_any_more():
    """Then the launch file starts it again."""
    from robot_perception_ros.tracker_node import TrackerNode

    def fail(times, failing=None):
        node = mock.Mock(failing=failing, gave_up=None, GIVE_UP_S=TrackerNode.GIVE_UP_S, GIVE_UP=TrackerNode.GIVE_UP)
        for now in times:
            TrackerNode.output_failed(node, ValueError("broken"), now)
        return node

    assert fail([0.1 * k for k in range(30)]).gave_up is None, "not for long enough"
    assert fail([0.0, 60.0]).gave_up is None, "a detector that hardly sends anything"
    node = fail([0.1 * k for k in range(40)])
    with pytest.raises(RuntimeError, match="no tracks"):
        TrackerNode.supervise_engine(node)
