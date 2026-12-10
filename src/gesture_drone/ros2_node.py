"""ROS 2 node that bridges gesture control commands to the PX4/MAVSDK client.

``GestureDroneNode`` subscribes to a ROS 2 topic carrying a control command
(published by the main gesture-control application) and forwards it to a
:class:`Px4Client`. It also optionally publishes hand-tracking status so other
ROS 2 tools can observe the pipeline.

The ``rclpy`` library is optional at import time. When absent the module stays
importable; the node simply cannot be spun up with ROS 2.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from .control_types import ControlCommand, ControlMode
from .px4_client import Px4Client, _MAVSDK_AVAILABLE

logger = logging.getLogger(__name__)

# Guarded import: rclpy is optional at import time.
try:  # pragma: no cover - exercised only when rclpy is absent/present
    import rclpy
    from rclpy.node import Node
    _RCLPY_AVAILABLE = True
except ImportError:  # pragma: no cover - import guard
    _RCLPY_AVAILABLE = False
    Node = None  # type: ignore[assignment]
    rclpy = None  # type: ignore[assignment]
    if __name__ == "__main__":
        print("rclpy (ROS 2 Python client) not installed.")

# Message type for the control topic. We use std_msgs Float64MultiArray to
# avoid depending on a custom message definition: the array layout is
# [pitch, roll, yaw, throttle, armed, mode_enum_value].
try:  # pragma: no cover - guarded import
    from std_msgs.msg import Float64MultiArray
    _STD_MSGS_AVAILABLE = True
except ImportError:  # pragma: no cover - import guard
    _STD_MSGS_AVAILABLE = False
    Float64MultiArray = None  # type: ignore[assignment]

# Fixed array layout of the control message (documented contract).
_CMD_LAYOUT = ("pitch", "roll", "yaw", "throttle", "armed", "mode")
_ARMED_INDEX = 4
_MODE_INDEX = 5


class GestureDroneNode(Node):
    """ROS 2 node bridging gesture ``ControlCommand`` messages to PX4.

    Subscribes to ``drone.ros2_topic`` (default ``/gesture_drone/cmd``) and
    forwards each decoded message to the injected :class:`Px4Client`.

    Parameters
    ----------
    topic:
        The ROS 2 topic to subscribe to for control commands.
    publish_rate_hz:
        Not directly used for publishing here; kept for API compatibility.
    client:
        The :class:`Px4Client` (or any ``DroneController``) to forward commands
        to. If ``None``, an attempt is made to build one from config.
    """

    def __init__(
        self,
        topic: str = "/gesture_drone/cmd",
        publish_rate_hz: float = 30.0,
        client: Optional[Px4Client] = None,
        node_name: str = "gesture_drone_node",
    ) -> None:
        if not _RCLPY_AVAILABLE:  # pragma: no cover - guarded import
            raise RuntimeError(
                "rclpy is not installed. Install ROS 2 and rclpy to run "
                "the GestureDroneNode."
            )

        super().__init__(node_name)

        self._topic = topic
        self._publish_rate_hz = publish_rate_hz
        self._client = client

        # Control command subscription.
        self._subscription = self.create_subscription(
            Float64MultiArray,
            topic,
            self._on_command,
            qos_profile=10,
        )
        logger.info("Subscribed to control topic '%s'.", topic)

        # Optional hand-tracking status publisher.
        self._status_publisher = self.create_publisher(
            Float64MultiArray,
            "/gesture_drone/status",
            qos_profile=10,
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _on_command(self, msg: Float64MultiArray) -> None:
        """Decode a Float64MultiArray into a ControlCommand and forward it."""
        try:
            command = self._decode_command(msg)
        except ValueError as exc:
            logger.warning("Dropping malformed control message: %s", exc)
            return

        if self._client is None:
            logger.warning("No drone controller attached; dropping command.")
            return

        ok = self._client.send_command(command)
        if not ok:
            logger.warning("send_command returned False for %s", command)

    @staticmethod
    def _decode_command(msg: Float64MultiArray) -> ControlCommand:
        """Convert a Float64MultiArray into a :class:`ControlCommand`.

        Expected layout: ``[pitch, roll, yaw, throttle, armed, mode]``.
        """
        values = list(msg.data)
        if len(values) < len(_CMD_LAYOUT):
            raise ValueError(
                f"Expected at least {len(_CMD_LAYOUT)} values, got {len(values)}."
            )

        pitch, roll, yaw, throttle = values[0:4]
        armed = bool(round(values[_ARMED_INDEX]))
        try:
            mode = ControlMode(values[_MODE_INDEX])
        except ValueError:
            # Unknown/empty mode string -> default to OFFBOARD.
            mode = ControlMode.OFFBOARD

        return ControlCommand(
            pitch=float(pitch),
            roll=float(roll),
            yaw=float(yaw),
            throttle=float(throttle),
            armed=armed,
            mode=mode,
            source="ros2",
        )

    def publish_status(self, hand_confidence: float = 0.0,
                       hand_present: bool = False) -> None:
        """Publish hand-tracking status for external consumers.

        Layout: ``[hand_present, hand_confidence]``.
        """
        if not _STD_MSGS_AVAILABLE:  # pragma: no cover - guarded import
            return
        msg = Float64MultiArray()
        msg.data = [1.0 if hand_present else 0.0, float(hand_confidence)]
        self._status_publisher.publish(msg)

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------
    def connect_client(self) -> bool:
        """Connect the underlying PX4 client (idempotent)."""
        if self._client is None:
            logger.warning("No client to connect.")
            return False
        return self._client.connect()


def create_node_from_config() -> "GestureDroneNode":
    """Build a :class:`GestureDroneNode` wired to config.yaml settings."""
    from .px4_client import build_from_config

    client = build_from_config()
    # Read ROS 2 settings from config.yaml without importing it eagerly.
    try:
        import os

        import yaml

        repo_root = os.path.join(os.path.dirname(__file__), "..", "..")
        config_path = os.path.join(repo_root, "config.yaml")
        cfg = {}
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
        drone_cfg = cfg.get("drone", {}) or {}
        topic = drone_cfg.get("ros2_topic", "/gesture_drone/cmd")
        node_name = drone_cfg.get("ros2_node", "gesture_drone_node")
        publish_rate_hz = float(drone_cfg.get("publish_rate_hz", 30.0))
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not read config.yaml, using defaults: %s", exc)
        topic = "/gesture_drone/cmd"
        node_name = "gesture_drone_node"
        publish_rate_hz = 30.0

    return GestureDroneNode(
        topic=topic,
        publish_rate_hz=publish_rate_hz,
        client=client,
        node_name=node_name,
    )
