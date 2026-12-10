"""Unit tests for :mod:`gesture_drone.control_mapper`.

These tests validate the mapping behaviour of :class:`ControlMapper`:

- THUMBS_UP arms and ramps throttle to a hover value.
- THUMBS_DOWN disarms and zeroes throttle.
- OPEN_PALM zeroes all axes while preserving armed state.
- Unknown / neutral gestures yield a zero (no-op) command.
- Every output axis stays within [-1.0, 1.0].
- The configured deadzone zeroes small input values.

They import the mapper from ``src/`` directly, so they can run without the
package being installed.
"""
import sys
from typing import List

# Make `src` importable regardless of the working directory / install state.
sys.path.insert(0, "src")

import pytest  # noqa: E402

from gesture_drone.control_mapper import ControlMapper  # noqa: E402
from gesture_drone.control_types import (  # noqa: E402
    ControlMode,
    Gesture,
    GestureResult,
    HandLandmark,
)

# A small, deterministic control_mapper config for tests so results are
# predictable and independent of config.yaml on disk.
TEST_CONFIG = {
    "control_mapper": {
        "max_pitch": 0.5,
        "max_roll": 0.5,
        "max_yaw": 0.5,
        "max_throttle": 0.5,
        "deadzone": 0.1,
    }
}


def _result(
    gesture: Gesture = Gesture.UNKNOWN,
    landmarks: List[HandLandmark] | None = None,
) -> GestureResult:
    """Build a :class:`GestureResult` with high confidence and optional landmarks."""
    return GestureResult(
        gesture=gesture,
        confidence=1.0,
        landmarks=landmarks or [],
    )


def _landmarks(**coords) -> List[HandLandmark]:
    """Build a 21-landmark hand; overrides come from *coords* (index -> x/y/z)."""
    landmarks: List[HandLandmark] = [HandLandmark() for _ in range(21)]
    for index, (x, y, z) in coords.items():
        landmarks[index] = HandLandmark(x=x, y=y, z=z, visibility=1.0)
    return landmarks


def _fresh_mapper() -> ControlMapper:
    """Return a mapper with default armed=False state for each test."""
    return ControlMapper(config=TEST_CONFIG)


def test_thumbs_up_arms_and_ramps_throttle():
    mapper = _fresh_mapper()
    cmd = mapper.map_gesture(_result(Gesture.THUMBS_UP))

    assert cmd.armed is True
    assert cmd.mode == ControlMode.OFFBOARD
    assert cmd.throttle > 0.0  # ramps to a hover, not a dead stop
    assert cmd.throttle <= 1.0
    # All other axes remain neutral when arming.
    assert cmd.pitch == 0.0 and cmd.roll == 0.0 and cmd.yaw == 0.0


def test_thumbs_down_disarms_and_zeroes_throttle():
    mapper = _fresh_mapper()
    # Arm first so there is an armed state to clear.
    mapper.map_gesture(_result(Gesture.THUMBS_UP))

    cmd = mapper.map_gesture(_result(Gesture.THUMBS_DOWN))
    assert cmd.armed is False
    assert cmd.throttle == 0.0
    assert cmd.pitch == 0.0 and cmd.roll == 0.0 and cmd.yaw == 0.0


def test_open_palm_zeroes_axes_and_keeps_armed_state():
    mapper = _fresh_mapper()
    mapper.map_gesture(_result(Gesture.THUMBS_UP))  # arm first

    cmd = mapper.map_gesture(_result(Gesture.OPEN_PALM))
    assert cmd.pitch == 0.0 and cmd.roll == 0.0 and cmd.yaw == 0.0
    assert cmd.throttle == 0.0
    # OPEN_PALM is hover/hold: it must not disarm a previously armed drone.
    assert cmd.armed is True


def test_unknown_gesture_yields_zero_command():
    mapper = _fresh_mapper()

    for gesture in (Gesture.UNKNOWN, Gesture.NEUTRAL):
        cmd = mapper.map_gesture(_result(gesture))
        assert cmd.pitch == 0.0
        assert cmd.roll == 0.0
        assert cmd.yaw == 0.0
        assert cmd.throttle == 0.0
        assert cmd.armed is False


def test_output_axes_stay_within_unit_range():
    mapper = _fresh_mapper()

    # Point far up-right and pinch fully closed to drive every axis hard.
    hand = _landmarks(
        0=(0.5, 0.5, 0.0),      # wrist at centre
        4=(0.49, 0.49, 0.0),    # thumb close to index -> tight pinch
        8=(0.9, 0.1, 0.0),      # index tip far up-right -> pitch/roll
    )
    for gesture in (Gesture.THUMBS_UP, Gesture.PINCH, Gesture.POINT):
        cmd = mapper.map_gesture(_result(gesture, hand))
        for axis in (cmd.pitch, cmd.roll, cmd.yaw, cmd.throttle):
            assert -1.0 <= axis <= 1.0


def test_deadzone_zeroes_small_inputs():
    mapper = _fresh_mapper()
    # deadzone = 0.1; a barely-open pinch is far from 1 - 0, but let's build a
    # pinch where the raw value is clearly inside the deadzone.
    # openness 0.9 -> throttle 0.1 (== deadzone), so use a more open pinch.
    hand = _landmarks(
        4=(0.0, 0.0, 0.0),
        8=(0.8, 0.0, 0.0),  # tips far apart -> openness ~0.8 -> throttle 0.2
    )
    cmd = mapper.map_gesture(_result(Gesture.PINCH, hand))
    # throttle 0.2 scaled by max_throttle 0.5 = 0.1, which is NOT below deadzone.
    assert cmd.throttle > 0.0

    # A nearly-open pinch (openness ~0.95 -> raw throttle 0.05 < deadzone 0.1).
    hand_open = _landmarks(
        4=(0.0, 0.0, 0.0),
        8=(0.95, 0.0, 0.0),
    )
    cmd = mapper.map_gesture(_result(Gesture.PINCH, hand_open))
    assert cmd.throttle == 0.0


def test_point_scales_direction_and_is_clamped():
    mapper = _fresh_mapper()

    # Hand far up-right from the wrist.
    hand = _landmarks(
        0=(0.5, 0.5, 0.0),
        8=(0.9, 0.1, 0.0),
    )
    cmd = mapper.map_gesture(_result(Gesture.POINT, hand))
    # Hand up -> pitch positive; hand right -> roll positive.
    assert cmd.pitch > 0.0
    assert cmd.roll > 0.0
    # Scaled by max_pitch/max_roll (0.5) so stays within limits.
    assert cmd.pitch <= 0.5
    assert cmd.roll <= 0.5


def test_mapper_defaults_match_contract_bounds():
    # Even with an empty config the mapper must keep outputs in range.
    mapper = ControlMapper(config={})
    cmd = mapper.map_gesture(_result(Gesture.THUMBS_UP))
    assert -1.0 <= cmd.throttle <= 1.0
    assert cmd.throttle > 0.0
