"""Start and stop, same for all nodes."""

import signal

import rclpy
from rclpy.executors import ExternalShutdownException


def on_interrupt(signum, frame):
    # ros2 launch sends Ctrl+C twice, use only the first
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


def run(node_class, args=None):
    """Spin a node until Ctrl+C."""

    signal.signal(signal.SIGINT, on_interrupt)
    try:
        rclpy.init(args=args)
        rclpy.spin(node_class())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # Ctrl+C in the middle of an rclpy message gives a RuntimeError
        if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
            raise
    finally:
        rclpy.try_shutdown()
