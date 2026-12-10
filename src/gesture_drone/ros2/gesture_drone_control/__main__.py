"""Entry point that starts the gesture drone ROS 2 node.

Run as a console script (``gesture_drone_node``) or with
``python -m gesture_drone_control``. It initializes ``rclpy``, builds the
bridge node from configuration, and spins until interrupted.
"""
from __future__ import annotations

import logging
import os
import sys

logging.basicConfig(level=logging.INFO)


def _ensure_core_importable() -> None:
    """Make ``src/`` importable so ``gesture_drone`` is found.

    When the core package is not installed as a site package, prepend the
    repository's ``src`` directory to ``sys.path`` so that
    ``gesture_drone.ros2_node`` can be imported.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    # .../ros2/gesture_drone_control -> .../src/gesture_drone/ros2/gesture_drone_control
    # We want the repo `src` directory.
    ros2_parent = os.path.dirname(os.path.dirname(here))  # .../src
    candidate_src = os.path.dirname(ros2_parent)  # repo root
    src_dir = os.path.join(candidate_src, "src")
    if os.path.isdir(src_dir) and src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def main() -> None:
    """Initialize ROS 2 and run the gesture drone node."""
    import rclpy

    _ensure_core_importable()

    from gesture_drone.ros2_node import GestureDroneNode, create_node_from_config

    rclpy.init()

    node = None
    try:
        node = create_node_from_config()
        # Attempt to connect the PX4 client (best effort).
        node.connect_client()
        logger = logging.getLogger("gesture_drone_control")
        logger.info("GestureDroneNode spinning. Press Ctrl-C to stop.")
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
