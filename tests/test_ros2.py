"""Tests for the PX4/MAVSDK command conversion (pure logic, no hardware).

These tests exercise :class:`Px4Client` setpoint building without any real
PX4 hardware. They verify that a :class:`ControlCommand` maps onto the expected
MAVSDK setpoint struct, and that the fallback behavior is correct when MAVSDK
is not installed.
"""
import sys

sys.path.insert(0, "src")

import pytest  # noqa: E402

from gesture_drone.control_types import ControlCommand, ControlMode  # noqa: E402
from gesture_drone.px4_client import (  # noqa: E402
    Px4Client,
    _MAVSDK_AVAILABLE,
)

# Whether MAVSDK is installed in the test environment.
requires_mavsdk = pytest.mark.skipif(
    not _MAVSDK_AVAILABLE,
    reason="mavsdk is not installed; hardware setpoints cannot be built.",
)


def _make_command(**overrides) -> ControlCommand:
    """Build a fully-armed ControlCommand with testable values."""
    defaults = {
        "pitch": 0.5,
        "roll": -0.25,
        "yaw": 0.1,
        "throttle": 0.8,
        "armed": True,
        "mode": ControlMode.OFFBOARD,
    }
    defaults.update(overrides)
    return ControlCommand(**defaults)


def test_connect_returns_false_without_mavsdk():
    """connect() should fail gracefully when MAVSDK is unavailable."""
    client = Px4Client()
    if _MAVSDK_AVAILABLE:
        pytest.skip("mavsdk installed; hardware connect path not tested here.")
    assert client.connect() is False
    assert client._connected is False


@requires_mavsdk
def test_armed_command_builds_velocity_setpoint():
    """An armed command should map to a VelocityNedBodyYawspeed setpoint."""
    client = Px4Client()
    command = _make_command(
        pitch=0.4, roll=-0.3, yaw=0.2, throttle=-0.5, armed=True
    )
    result = client._build_setpoint(command)
    assert result is not None, "Expected a setpoint for an armed command."
    kind, setpoint = result
    assert kind == "velocity"
    # pitch -> velocity north, roll -> velocity east,
    # throttle -> negative velocity down (up is negative down), yaw -> yawspeed.
    assert setpoint.velocity_north_m_s == pytest.approx(0.4)
    assert setpoint.velocity_east_m_s == pytest.approx(-0.3)
    assert setpoint.velocity_down_m_s == pytest.approx(0.5)
    assert setpoint.yawspeed_deg_s == pytest.approx(0.2)


@requires_mavsdk
def test_throttle_up_maps_to_negative_down_velocity():
    """Positive throttle (up) should produce upward (negative-NED-down) motion."""
    client = Px4Client()
    command = _make_command(pitch=0.0, roll=0.0, yaw=0.0, throttle=1.0)
    _, setpoint = client._build_setpoint(command)
    assert setpoint.velocity_down_m_s == pytest.approx(-1.0)


@requires_mavsdk
def test_disarmed_command_publishes_zero_hold():
    """A disarmed command should fall back to a zero-velocity hold."""
    client = Px4Client()
    command = _make_command(
        pitch=0.9, roll=0.9, yaw=0.9, throttle=0.9, armed=False
    )
    _, setpoint = client._build_setpoint(command)
    assert setpoint.velocity_north_m_s == pytest.approx(0.0)
    assert setpoint.velocity_east_m_s == pytest.approx(0.0)
    assert setpoint.velocity_down_m_s == pytest.approx(0.0)
    assert setpoint.yawspeed_deg_s == pytest.approx(0.0)


def test_send_command_without_mavsdk_returns_false():
    """send_command() should return False when MAVSDK is unavailable."""
    client = Px4Client()
    if _MAVSDK_AVAILABLE:
        # No connected system, so it should still be False (not connected).
        assert client.send_command(_make_command()) is False
        return
    assert client.send_command(_make_command()) is False


def test_ros2_decode_roundtrip():
    """A Float64MultiArray should decode to the expected ControlCommand."""
    from gesture_drone.ros2_node import GestureDroneNode

    if not hasattr(GestureDroneNode, "_decode_command"):
        pytest.fail("GestureDroneNode is not importable.")
    # _decode_command is static and does not need an instance.
    pytest.importorskip("numpy")
    pytest.importorskip("std_msgs")
    import numpy as np
    from std_msgs.msg import Float64MultiArray

    msg = Float64MultiArray()
    msg.data = np.array(
        [0.3, -0.2, 0.1, 0.7, 1.0, ControlMode.OFFBOARD.value],
        dtype=float,
    ).tolist()
    cmd = GestureDroneNode._decode_command(msg)
    assert cmd.pitch == pytest.approx(0.3)
    assert cmd.roll == pytest.approx(-0.2)
    assert cmd.yaw == pytest.approx(0.1)
    assert cmd.throttle == pytest.approx(0.7)
    assert cmd.armed is True
    assert cmd.mode == ControlMode.OFFBOARD
    assert cmd.source == "ros2"
