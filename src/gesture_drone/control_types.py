"""Shared data types and interface contracts for gesture-drone-control.

These types are the single source of truth that every independent module
imports from, so the modules can be developed in parallel without conflicts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class Gesture(Enum):
    """Semantic gestures recognized from hand landmarks."""

    OPEN_PALM = "open_palm"       # hover / hold
    CLOSED_FIST = "closed_fist"   # stop / brake
    PINCH = "pinch"               # grab / engage throttle
    POINT = "point"               # direction / move
    THUMBS_UP = "thumbs_up"       # takeoff / arm
    THUMBS_DOWN = "thumbs_down"   # land / disarm
    VICTORY = "victory"           # switch mode
    NEUTRAL = "neutral"           # no command
    UNKNOWN = "unknown"


class ControlMode(Enum):
    """Flight control modes for the drone."""

    OFFBOARD = "OFFBOARD"
    POSITION = "POSITION"
    ALTITUDE = "ALTITUDE"
    MANUAL = "MANUAL"


@dataclass
class HandLandmark:
    """A single 21-point MediaPipe hand landmark (normalized coordinates)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    visibility: float = 1.0


@dataclass
class HandFrame:
    """A complete detected hand, ready for gesture recognition."""

    landmarks: List[HandLandmark] = field(default_factory=list)
    handedness: Optional[str] = None   # "Left" | "Right" | None
    timestamp: float = 0.0
    confidence: float = 0.0


@dataclass
class GestureResult:
    """Output of a gesture recognizer."""

    gesture: Gesture = Gesture.UNKNOWN
    confidence: float = 0.0
    landmarks: List[HandLandmark] = field(default_factory=list)
    raw_features: List[float] = field(default_factory=list)


@dataclass
class ControlCommand:
    """Normalized [-1.0, 1.0] drone control command."""

    pitch: float = 0.0      # forward / backward
    roll: float = 0.0       # left / right
    yaw: float = 0.0        # rotate
    throttle: float = 0.0   # up / down
    armed: bool = False
    mode: ControlMode = ControlMode.OFFBOARD
    source: str = "gesture"


# ---------------------------------------------------------------------------
# Interface contracts implemented by the independent modules.
# Each module imports these types but does NOT redefine them.
# ---------------------------------------------------------------------------

class HandLandmarkTracker:
    """Contract: MediaPipe-based hand tracker.

    process(cv_frame) -> Optional[HandFrame]
    """

    def process(self, cv_frame) -> Optional[HandFrame]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class GestureRecognizer:
    """Contract: maps a HandFrame to a GestureResult."""

    def recognize(self, hand_frame: HandFrame) -> GestureResult:
        raise NotImplementedError

    def calibrate(self, samples) -> None:
        """Optional: update user-specific mapping from calibration samples."""
        raise NotImplementedError


class ControlMapper:
    """Contract: maps a GestureResult to a ControlCommand."""

    def map_gesture(self, result: GestureResult) -> ControlCommand:
        raise NotImplementedError


class DroneController:
    """Contract: sends ControlCommands to the real drone (ROS 2 / PX4)."""

    def connect(self) -> bool:
        raise NotImplementedError

    def send_command(self, command: ControlCommand) -> bool:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
