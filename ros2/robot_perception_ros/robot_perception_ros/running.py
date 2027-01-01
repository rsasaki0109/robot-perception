"""How the nodes of this package run and end."""

import signal

import rclpy
from rclpy.executors import ExternalShutdownException


def run(make, use=rclpy.spin):
    """use(make()), until it returns or the node is told to end, by Ctrl-C or SIGTERM. Whatever fails from then on, as there
    is nobody to publish to any more, is no error: in a log it would hide the real ones. Returns what `use` returns, or None."""
    told = False

    def end(*_):
        nonlocal told
        if not told:  # On Ctrl-C both the terminal and `ros2 launch` send SIGINT.
            told = True
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, end)
    node = None
    try:
        rclpy.init()
        node = make()
        return use(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        return None
    except Exception:
        if rclpy.ok() and not told:
            raise
        return None
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Nothing may interrupt the cleanup.
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
