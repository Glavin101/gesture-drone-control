"""Unit tests for rule-based gesture recognition.

Uses synthetic :class:`HandFrame` landmark sets (open palm, fist, pinch, point)
to exercise :class:`GestureRecognizer` without requiring MediaPipe or a camera.
"""
import sys

sys.path.insert(0, "src")

import unittest

from gesture_drone.control_types import Gesture, GestureResult, HandFrame, HandLandmark
from gesture_drone.gesture_recognizer import (
    GestureRecognizer,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    _euclid,
)

# Landmark indices used to place synthetic joints.
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20


def _make_landmarks(placements):
    """Build a 21-landmark set.

    All landmarks default to a collapsed position at the wrist (so fingers are
    curled) unless overridden via ``placements``: a mapping of landmark index ->
    ``(x, y)``.
    """
    wrist = (0.5, 0.9)
    lms = [HandLandmark(x=wrist[0], y=wrist[1]) for _ in range(21)]
    for idx, (x, y) in placements.items():
        lms[idx].x = x
        lms[idx].y = y
    return lms


def _frame(placements):
    return HandFrame(landmarks=_make_landmarks(placements))


def _open_palm_frame():
    """All five fingers extended away from the wrist (y grows downward)."""
    return _frame(
        {
            INDEX_MCP: (0.55, 0.75),
            6: (0.57, 0.55),
            INDEX_TIP: (0.58, 0.30),
            MIDDLE_MCP: (0.63, 0.75),
            10: (0.65, 0.55),
            MIDDLE_TIP: (0.66, 0.30),
            RING_MCP: (0.71, 0.75),
            14: (0.73, 0.55),
            RING_TIP: (0.74, 0.30),
            PINKY_MCP: (0.78, 0.75),
            18: (0.80, 0.55),
            PINKY_TIP: (0.81, 0.30),
            THUMB_MCP: (0.40, 0.75),
            3: (0.35, 0.60),
            THUMB_TIP: (0.30, 0.45),
        }
    )


def _fist_frame():
    """All five fingers curled in toward the wrist."""
    return _frame(
        {
            INDEX_MCP: (0.55, 0.75),
            6: (0.56, 0.70),
            INDEX_TIP: (0.54, 0.72),
            MIDDLE_MCP: (0.63, 0.75),
            10: (0.64, 0.70),
            MIDDLE_TIP: (0.62, 0.72),
            RING_MCP: (0.71, 0.75),
            14: (0.72, 0.70),
            RING_TIP: (0.70, 0.72),
            PINKY_MCP: (0.78, 0.75),
            18: (0.79, 0.70),
            PINKY_TIP: (0.77, 0.72),
            THUMB_MCP: (0.45, 0.78),
            3: (0.47, 0.76),
            THUMB_TIP: (0.48, 0.75),
        }
    )


def _pinch_frame():
    """Thumb and index tips close together; other fingers curled."""
    return _frame(
        {
            INDEX_MCP: (0.50, 0.72),
            6: (0.47, 0.65),
            INDEX_TIP: (0.46, 0.60),
            MIDDLE_MCP: (0.63, 0.75),
            10: (0.64, 0.70),
            MIDDLE_TIP: (0.62, 0.72),
            RING_MCP: (0.71, 0.75),
            14: (0.72, 0.70),
            RING_TIP: (0.70, 0.72),
            PINKY_MCP: (0.78, 0.75),
            18: (0.79, 0.70),
            PINKY_TIP: (0.77, 0.72),
            THUMB_MCP: (0.45, 0.70),
            3: (0.45, 0.64),
            THUMB_TIP: (0.46, 0.60),
        }
    )


def _point_frame():
    """Only the index finger extended; others curled."""
    return _frame(
        {
            INDEX_MCP: (0.55, 0.75),
            6: (0.57, 0.55),
            INDEX_TIP: (0.58, 0.30),
            MIDDLE_MCP: (0.63, 0.75),
            10: (0.64, 0.70),
            MIDDLE_TIP: (0.62, 0.72),
            RING_MCP: (0.71, 0.75),
            14: (0.72, 0.70),
            RING_TIP: (0.70, 0.72),
            PINKY_MCP: (0.78, 0.75),
            18: (0.79, 0.70),
            PINKY_TIP: (0.77, 0.72),
            THUMB_MCP: (0.45, 0.78),
            3: (0.47, 0.76),
            THUMB_TIP: (0.48, 0.75),
        }
    )


class GestureRecognizerTest(unittest.TestCase):
    def setUp(self):
        self.recognizer = GestureRecognizer(config_path="config.yaml")

    def test_open_palm_recognized(self):
        result = self.recognizer.recognize(_open_palm_frame())
        self.assertEqual(result.gesture, Gesture.OPEN_PALM)
        self.assertGreaterEqual(result.confidence, 0.7)

    def test_closed_fist_recognized(self):
        result = self.recognizer.recognize(_fist_frame())
        self.assertEqual(result.gesture, Gesture.CLOSED_FIST)
        self.assertGreaterEqual(result.confidence, 0.7)

    def test_pinch_recognized(self):
        result = self.recognizer.recognize(_pinch_frame())
        self.assertEqual(result.gesture, Gesture.PINCH)
        self.assertGreaterEqual(result.confidence, 0.7)

    def test_point_recognized(self):
        result = self.recognizer.recognize(_point_frame())
        self.assertEqual(result.gesture, Gesture.POINT)
        self.assertGreaterEqual(result.confidence, 0.7)

    def test_empty_frame_returns_unknown(self):
        result = self.recognizer.recognize(HandFrame(landmarks=[]))
        self.assertEqual(result.gesture, Gesture.UNKNOWN)

    def test_invalid_landmark_count_returns_unknown(self):
        result = self.recognizer.recognize(
            HandFrame(landmarks=[HandLandmark() for _ in range(5)])
        )
        self.assertEqual(result.gesture, Gesture.UNKNOWN)

    def test_result_carries_raw_features(self):
        result = self.recognizer.recognize(_open_palm_frame())
        self.assertIsInstance(result.raw_features, list)
        self.assertGreater(len(result.raw_features), 0)

    def test_returns_gesture_result_type(self):
        result = self.recognizer.recognize(_open_palm_frame())
        self.assertIsInstance(result, GestureResult)

    def test_calibrate_is_noop(self):
        # Should not raise and should return None.
        self.assertIsNone(self.recognizer.calibrate([]))


class GeometryTest(unittest.TestCase):
    """Sanity checks on the internal geometry helper."""

    def test_euclid_zero_for_same_point(self):
        a = HandLandmark(x=0.3, y=0.4)
        self.assertAlmostEqual(_euclid(a, a), 0.0, places=6)

    def test_euclid_positive_for_distinct_points(self):
        a = HandLandmark(x=0.0, y=0.0)
        b = HandLandmark(x=0.3, y=0.4)
        self.assertAlmostEqual(_euclid(a, b), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
