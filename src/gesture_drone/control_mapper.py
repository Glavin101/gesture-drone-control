"""Map a :class:`GestureResult` to a :class:`ControlCommand`.

This module implements the ``feature/control-mapping`` contract described in
``spec/architecture.md``. It is the middle step in the data pipeline:

    HandFrame -> GestureResult -> **ControlCommand** -> DroneController

It imports the shared types from :mod:`gesture_drone.control_types` and reads
its tuning parameters from the ``control_mapper`` namespace in ``config.yaml``.
It owns no other module's files.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

from .control_types import (
    ControlCommand,
    ControlMode,
    Gesture,
    GestureResult,
    HandLandmark,
)

# ---------------------------------------------------------------------------
# MediaPipe hand landmark indices (0..20) used for gesture geometry.
# See https://google.github.io/mediapipe/solutions/hands for the full layout.
# ---------------------------------------------------------------------------
_WRIST = 0
_THUMB_TIP = 4
_INDEX_MCP = 5
_INDEX_TIP = 8

# Default tuning values, matching config.yaml. Used only as a defensive
# fallback when the file (or PyYAML) is unavailable.
_DEFAULTS: Dict[str, float] = {
    "max_pitch": 0.5,
    "max_roll": 0.5,
    "max_yaw": 0.5,
    "max_throttle": 0.5,
    "deadzone": 0.05,
}

_HOVER_THROTTLE = 0.5  # throttle used to hold a stable hover after arming.


def _clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    """Clamp *value* into the inclusive ``[low, high]`` range."""
    return max(low, min(high, value))


def _euclidean(a: HandLandmark, b: HandLandmark) -> float:
    """Euclidean distance between two normalized landmarks."""
    return math.hypot(a.x - b.x, a.y - b.y)


def _apply_deadzone(value: float, deadzone: float) -> float:
    """Return 0.0 when the magnitude is below *deadzone*, else *value*."""
    if abs(value) < deadzone:
        return 0.0
    return value


class ControlMapper:
    """Maps a :class:`GestureResult` to a :class:`ControlCommand`.

    The mapper is **stateful** with respect to the armed flag: arming with
    ``THUMBS_UP`` and disarming with ``THUMBS_DOWN`` persist across calls, so
    gesture commands that don't explicitly arm/disarm (e.g. ``OPEN_PALM``,
    ``POINT``) preserve the current armed state.

    Gesture behaviour
    -----------------
    - ``THUMBS_UP``    : arm, ramp throttle to hover (~0.5), mode ``OFFBOARD``.
    - ``THUMBS_DOWN``  : disarm, throttle to 0 (land / disarm).
    - ``OPEN_PALM``    : hover / hold — all axes 0, armed state preserved.
    - ``CLOSED_FIST``  : brake — all axes 0, armed state preserved.
    - ``PINCH``        : engage throttle from pinch openness (closer = more).
    - ``POINT``        : directional movement from index-fingertip position
                         relative to the wrist, and yaw from hand height.
    - ``NEUTRAL`` /
      ``UNKNOWN``      : all axes 0 (no command).

    All produced axis values are deadzone-filtered and scaled by the
    ``control_mapper`` limits from ``config.yaml``, so every output axis stays
    within ``[-1.0, 1.0]``.
    """

    def __init__(self, config: Optional[Dict] = None) -> None:
        # Read the `control_mapper` namespace from the supplied config dict or
        # from config.yaml on disk, falling back to defaults defensively.
        cfg = self._extract_control_mapper_config(config)
        self.max_pitch: float = float(cfg.get("max_pitch", _DEFAULTS["max_pitch"]))
        self.max_roll: float = float(cfg.get("max_roll", _DEFAULTS["max_roll"]))
        self.max_yaw: float = float(cfg.get("max_yaw", _DEFAULTS["max_yaw"]))
        self.max_throttle: float = float(
            cfg.get("max_throttle", _DEFAULTS["max_throttle"])
        )
        self.deadzone: float = float(cfg.get("deadzone", _DEFAULTS["deadzone"]))

        # Persisted armed state so hover/brake/move don't silently disarm.
        self._armed: bool = False

    # -- configuration -----------------------------------------------------

    @staticmethod
    def _extract_control_mapper_config(config: Optional[Dict]) -> Dict:
        """Return the ``control_mapper`` sub-dict from *config*.

        When *config* is ``None`` the mapper falls back to ``config.yaml`` on
        disk (if loadable) so production code gets real tuning values by
        default, while tests can inject a dict for deterministic behaviour.
        """
        if isinstance(config, dict):
            section = config.get("control_mapper")
            if isinstance(section, dict):
                return section
            return {}
        return ControlMapper._load_config_from_disk().get("control_mapper", {})

    @staticmethod
    def _load_config_from_disk() -> Dict:
        """Best-effort load of ``config.yaml``; returns defaults on failure."""
        try:
            import yaml  # local import: optional dependency
        except ImportError:
            return {}

        # Search common locations for the repo's config.yaml.
        candidates = [
            Path.cwd() / "config.yaml",
            Path(__file__).resolve().parents[2] / "config.yaml",
        ]
        for path in candidates:
            try:
                if path.is_file():
                    with path.open("r", encoding="utf-8") as fh:
                        data = yaml.safe_load(fh)
                    if isinstance(data, dict):
                        return data
            except (OSError, yaml.YAMLError):
                continue
        return {}

    # -- public API --------------------------------------------------------

    def map_gesture(self, result: GestureResult) -> ControlCommand:
        """Map a gesture result to a normalized control command."""
        gesture = result.gesture if result is not None else Gesture.UNKNOWN
        landmarks = getattr(result, "landmarks", []) or []
        landmarks = [lm for lm in landmarks if isinstance(lm, HandLandmark)]

        cmd = ControlCommand(source="gesture")

        if gesture == Gesture.THUMBS_UP:
            self._armed = True
            cmd.armed = True
            cmd.mode = ControlMode.OFFBOARD
            # The hover is a fixed setpoint (~0.5), so clamp it to the throttle
            # limit rather than scaling it down by the limit.
            cmd.throttle = self._clamp_throttle(_HOVER_THROTTLE)

        elif gesture == Gesture.THUMBS_DOWN:
            self._armed = False
            cmd.armed = False
            cmd.throttle = 0.0

        elif gesture == Gesture.OPEN_PALM:
            # Hover / hold: all axes zeroed, keep the armed state.
            cmd.armed = self._armed

        elif gesture == Gesture.CLOSED_FIST:
            # Brake: stop all motion, keep the armed state.
            cmd.armed = self._armed

        elif gesture == Gesture.PINCH:
            cmd.armed = self._armed
            cmd.throttle = self._pinch_throttle(landmarks)

        elif gesture == Gesture.POINT:
            cmd.armed = self._armed
            pitch, roll, yaw = self._point_direction(landmarks)
            cmd.pitch = self._scale(pitch, self.max_pitch)
            cmd.roll = self._scale(roll, self.max_roll)
            cmd.yaw = self._scale(yaw, self.max_yaw)

        else:  # NEUTRAL / UNKNOWN / VICTORY (no direction) -> no command.
            cmd.armed = self._armed

        return cmd

    # -- gesture helpers ---------------------------------------------------

    def _scale(self, value: float, max_value: float) -> float:
        """Deadzone-filter, then scale a raw [-1,1] value to ±max_value."""
        value = _apply_deadzone(value, self.deadzone)
        value = _clamp(value, -1.0, 1.0)
        return _clamp(value * max_value, -max_value, max_value)

    def _scale_throttle(self, value: float) -> float:
        """Scale a raw throttle value using the throttle limit."""
        return self._scale(value, self.max_throttle)

    def _clamp_throttle(self, value: float) -> float:
        """Clamp a fixed throttle setpoint to ±max_throttle (no scaling)."""
        value = _apply_deadzone(value, self.deadzone)
        return _clamp(value, -self.max_throttle, self.max_throttle)

    def _pinch_throttle(self, landmarks: List[HandLandmark]) -> float:
        """Derive throttle from pinch openness (closer pinch = more throttle)."""
        thumb = self._landmark(landmarks, _THUMB_TIP)
        index = self._landmark(landmarks, _INDEX_TIP)
        if thumb is None or index is None:
            return 0.0

        # Distance between the pinching fingertips. When fully closed this is
        # near 0 -> throttle near 1 (max). More open -> less throttle.
        openness = _euclidean(thumb, index)
        throttle = 1.0 - _clamp(openness, 0.0, 1.0)
        return self._scale_throttle(throttle)

    def _point_direction(
        self, landmarks: List[HandLandmark]
    ) -> tuple[float, float, float]:
        """Compute (pitch, roll, yaw) from a pointing hand's geometry.

        Uses the index fingertip position relative to the wrist so the motion
        is intuitive: hand up -> forward (pitch+), hand right -> roll+.
        Yaw is derived from the hand's vertical height (wrist y).
        """
        wrist = self._landmark(landmarks, _WRIST)
        index_tip = self._landmark(landmarks, _INDEX_TIP)
        if wrist is None or index_tip is None:
            return 0.0, 0.0, 0.0

        # MediaPipe y is inverted (0 at the top of the frame), so a hand held
        # up has a *smaller* tip.y than the wrist -> positive pitch (forward).
        pitch = _clamp(wrist.y - index_tip.y, -1.0, 1.0)
        # Hand moved to the right of the wrist -> positive roll.
        roll = _clamp(index_tip.x - wrist.x, -1.0, 1.0)
        # Hand height around the vertical centre drives yaw: raise hand to
        # yaw one way, lower it to yaw the other. Normalized by 0.5 so a hand
        # at the frame edge approaches the ±1.0 bound.
        yaw = _clamp((0.5 - wrist.y) * 2.0, -1.0, 1.0)
        return pitch, roll, yaw

    @staticmethod
    def _landmark(
        landmarks: List[HandLandmark], index: int
    ) -> Optional[HandLandmark]:
        """Return landmark at *index* if present and visible enough."""
        if index < 0 or index >= len(landmarks):
            return None
        lm = landmarks[index]
        if lm.visibility < 0.5:  # ignore occluded / low-confidence landmarks
            return None
        return lm

# The mapper degrades to built-in defaults when PyYAML is absent, so importing
# this module always succeeds even without optional dependencies installed.
