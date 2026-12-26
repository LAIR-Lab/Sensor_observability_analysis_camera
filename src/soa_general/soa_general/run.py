"""Shared start and stop of the two nodes."""

import signal

import rclpy
from rclpy.executors import ExternalShutdownException


def on_interrupt(signum, frame):
    # Ctrl+C under `ros2 launch` arrives twice: act on the first one only.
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
        # Ctrl+C while rclpy converts a message comes out as a RuntimeError
        if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
            raise
    finally:
        rclpy.try_shutdown()
