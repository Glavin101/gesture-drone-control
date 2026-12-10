"""Rule-based gesture classification from hand landmarks.

This module turns a :class:`HandFrame` of 21 normalized MediaPipe landmarks into
a semantic :class:`Gesture` (open palm, fist, pinch, point, thumbs up/down, ...)
using simple geometric heuristics (finger curl/extend relative to the wrist,
thumb-to-index distance, thumb orientation). It is owned by the
``feature/hand-tracking`` branch and imports shared types from
:mod:`gesture_drone.control_types`.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

import yaml

from .control_types import (
    Gesture,
    GestureRecognizer,
    GestureResult,
    HandFrame,
    HandLandmark,
)

# ---------------------------------------------------------------------------
# MediaPipe hand landmark indices (21 landmarks, 0 = wrist).
# ---------------------------------------------------------------------------
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

# The four non-thumb fingers: (tip, pip, mcp). A finger is "extended" when its
# tip is significantly farther from the wrist than its PIP joint.
_FINGERS = (
    (INDEX_TIP, INDEX_PIP, INDEX_MCP),
    (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
    (RING_TIP, RING_PIP, RING_MCP),
    (PINKY_TIP, PINKY_PIP, PINKY_MCP),
)
# Thumb uses (tip, ip, mcp) because it lacks a PIP in the same sense.
_THUMB = (THUMB_TIP, THUMB_IP, THUMB_MCP)

_DEFAULT_CONFIG_PATH = "config.yaml"

# Default per-gesture confidence thresholds (overridden from config.yaml).
_DEFAULT_THRESHOLDS = {
    "open_palm": 0.7,
    "closed_fist": 0.7,
    "pinch": 0.7,
    "point": 0.7,
    "thumbs_up": 0.7,
    "thumbs_down": 0.7,
}
_DEFAULT_MIN_CONFIDENCE = 0.6


def _euclid(a: HandLandmark, b: HandLandmark) -> float:
    """Return the normalized (x, y) planar distance between two landmarks."""
    dx = a.x - b.x
    dy = a.y - b.y
    return float((dx * dx + dy * dy) ** 0.5)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _load_recognizer_config(config_path: str = _DEFAULT_CONFIG_PATH) -> dict:
    """Load ``gesture_recognizer`` settings from the YAML config defensively."""
    defaults = {
        "min_confidence": _DEFAULT_MIN_CONFIDENCE,
        "thresholds": dict(_DEFAULT_THRESHOLDS),
    }
    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError):
        cfg = {}

    section = cfg.get("gesture_recognizer", {}) if isinstance(cfg, dict) else {}

    thresholds = dict(_DEFAULT_THRESHOLDS)
    configured_thresholds = section.get("thresholds", {})
    if isinstance(configured_thresholds, dict):
        for key in thresholds:
            if key in configured_thresholds:
                thresholds[key] = float(configured_thresholds[key])

    return {
        "min_confidence": float(
            section.get("min_confidence", _DEFAULT_MIN_CONFIDENCE)
        ),
        "thresholds": thresholds,
    }


class GestureRecognizer(GestureRecognizer):
    """Classify gestures from hand landmark geometry using rule-based heuristics.

    Attributes:
        min_confidence (float): Below this score a gesture is treated as
            ambiguous (no confident command) rather than a hard match.
        thresholds (dict): Per-gesture minimum confidence required to emit that
            specific gesture.
    """

    def __init__(self, config_path: str = _DEFAULT_CONFIG_PATH) -> None:
        settings = _load_recognizer_config(config_path)
        self.min_confidence = settings["min_confidence"]
        self.thresholds = settings["thresholds"]

    # -- public API ---------------------------------------------------------

    def recognize(self, hand_frame: HandFrame) -> GestureResult:
        """Classify a hand frame into a :class:`GestureResult`.

        Returns ``UNKNOWN`` for empty/invalid frames. When a hand is present but
        no gesture reaches its confidence threshold, returns ``NEUTRAL`` with the
        best observed confidence (so downstream treats it as "no command").
        """
        if hand_frame is None or len(hand_frame.landmarks) != 21:
            return GestureResult(gesture=Gesture.UNKNOWN, confidence=0.0)

        lms = hand_frame.landmarks
        features = self._compute_features(lms)

        # Evaluate each candidate gesture and keep the most confident.
        best_gesture: Gesture = Gesture.NEUTRAL
        best_score: float = 0.0

        candidates = (
            (Gesture.OPEN_PALM, "open_palm", self._score_open_palm),
            (Gesture.CLOSED_FIST, "closed_fist", self._score_closed_fist),
            (Gesture.PINCH, "pinch", self._score_pinch),
            (Gesture.POINT, "point", self._score_point),
            (Gesture.THUMBS_UP, "thumbs_up", self._score_thumbs_up),
            (Gesture.THUMBS_DOWN, "thumbs_down", self._score_thumbs_down),
        )

        for gesture, key, scorer in candidates:
            score = _clamp(scorer(lms, features))
            if score > best_score:
                best_score = score
                best_gesture = gesture

        threshold = float(self.thresholds.get(best_gesture.value, self.min_confidence))

        if best_score < threshold:
            # Ambiguous: a hand is present but no gesture is confident enough.
            return GestureResult(
                gesture=Gesture.NEUTRAL,
                confidence=best_score,
                landmarks=list(lms),
                raw_features=features,
            )

        return GestureResult(
            gesture=best_gesture,
            confidence=best_score,
            landmarks=list(lms),
            raw_features=features,
        )

    def calibrate(self, samples) -> None:
        """No-op placeholder; the calibration module fills this in later."""
        # A real implementation would learn user-specific mappings from
        # `samples`. For rule-based recognition this is intentionally a no-op.
        return None

    # -- feature computation ------------------------------------------------

    def _compute_features(self, lms: Sequence[HandLandmark]) -> List[float]:
        """Build a flat feature vector used for classification and calibration.

        The vector is: per-finger curl scores (index, middle, ring, pinky),
        thumb extension, thumb-index tip distance, and thumb vertical direction.
        """
        curl_scores = [self._curl_score(lms, *f) for f in _FINGERS]
        thumb_ext = self._curl_score(lms, *_THUMB)
        thumb_index_distance = _euclid(lms[THUMB_TIP], lms[INDEX_TIP])
        # Thumb vertical orientation: positive when the thumb tip is above the
        # wrist (y grows downward in image space).
        thumb_up = float(lms[WRIST].y - lms[THUMB_TIP].y)

        features = list(curl_scores)
        features.append(thumb_ext)
        features.append(thumb_index_distance)
        features.append(thumb_up)
        return features

    def _curl_score(self, lms, tip: int, pip: int, mcp: int) -> float:
        """Return a finger-extension score in [0, 1] (1 = fully extended).

        Uses the ratio of tip-to-wrist distance over PIP-to-wrist distance: an
        extended finger has the tip farther from the wrist than its PIP joint.
        """
        wrist = lms[WRIST]
        tip_d = _euclid(lms[tip], wrist)
        pip_d = _euclid(lms[pip], wrist)
        # Guard against a degenerate / zero-length reference.
        if pip_d < 1e-6:
            return 0.0
        ratio = tip_d / pip_d
        # Map ratio in [0.8, 1.4] to score in [0, 1].
        return _clamp((ratio - 0.8) / 0.6)

    # -- gesture scorers ----------------------------------------------------

    def _score_open_palm(self, lms, features) -> float:
        """All five fingers extended."""
        curl = features[0:4]
        thumb = features[4]
        return (sum(curl) + thumb) / 5.0

    def _score_closed_fist(self, lms, features) -> float:
        """All five fingers curled."""
        curl = features[0:4]
        thumb = features[4]
        return (sum(1.0 - c for c in curl) + (1.0 - thumb)) / 5.0

    def _score_pinch(self, lms, features) -> float:
        """Thumb and index tips close together, other fingers curled."""
        thumb_index_distance = features[5]
        wrist_to_mcp = _euclid(lms[WRIST], lms[INDEX_MCP])
        reference = max(wrist_to_mcp, 1e-6)
        # Small distance -> high pinch score.
        proximity = _clamp(1.0 - (thumb_index_distance / reference))
        others_curled = (sum(1.0 - c for c in features[1:4])) / 3.0
        return (proximity * 0.6) + (others_curled * 0.4)

    def _score_point(self, lms, features) -> float:
        """Index extended, middle/ring/pinky curled (thumb relaxed)."""
        index_ext = features[0]
        others_curled = (sum(1.0 - c for c in features[1:4])) / 3.0
        return (index_ext * 0.6) + (others_curled * 0.4)

    def _score_thumbs_up(self, lms, features) -> float:
        """Thumb extended and pointing up; other fingers curled."""
        return self._thumb_direction_score(lms, features, up=True)

    def _score_thumbs_down(self, lms, features) -> float:
        """Thumb extended and pointing down; other fingers curled."""
        return self._thumb_direction_score(lms, features, up=False)

    def _thumb_direction_score(self, lms, features, up: bool) -> float:
        thumb_ext = features[4]
        thumb_vertical = features[6]
        others_curled = (sum(1.0 - c for c in features[0:4])) / 4.0

        # Direction magnitude: use wrist-to-mcp distance as a scale reference.
        reference = max(_euclid(lms[WRIST], lms[THUMB_MCP]), 1e-6)
        direction_mag = thumb_vertical / reference
        if up:
            direction = _clamp(direction_mag / 0.6)
        else:
            direction = _clamp((-direction_mag) / 0.6)

        return (thumb_ext * 0.4) + (direction * 0.4) + (others_curled * 0.2)
