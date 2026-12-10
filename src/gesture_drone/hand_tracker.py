"""MediaPipe-based hand landmark tracking.

This module converts an OpenCV BGR frame into a :class:`HandFrame` containing the
21 normalized hand landmarks detected by MediaPipe Hands. It is owned by the
``feature/hand-tracking`` branch and imports all shared types from
:mod:`gesture_drone.control_types` rather than redefining them.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import yaml

from .control_types import HandFrame, HandLandmark, HandLandmarkTracker

# MediaPipe is an optional runtime dependency. We import it lazily so the module
# can be imported (and unit-tested) even when MediaPipe / OpenCV are not present.
try:
    import mediapipe as mp  # type: ignore

    _MP_AVAILABLE = True
    _MP_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:  # pragma: no cover - depends on local install
    mp = None  # type: ignore
    _MP_AVAILABLE = False
    _MP_IMPORT_ERROR = exc

_DEFAULT_CONFIG_PATH = "config.yaml"


def _load_hand_tracker_config(config_path: str = _DEFAULT_CONFIG_PATH) -> dict:
    """Load ``hand_tracker`` / ``camera`` settings from the YAML config.

    Settings are read defensively: if the config file or any key is missing, a
    sensible default is used so the tracker still constructs successfully.
    """
    defaults = {
        "static_image_mode": False,
        "max_num_hands": 1,
        "min_detection_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        # Camera settings (frame dimensions are used to clamp / validate input).
        "width": 640,
        "height": 480,
    }

    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError):
        cfg = {}

    hand_tracker_cfg = cfg.get("hand_tracker", {}) if isinstance(cfg, dict) else {}
    camera_cfg = cfg.get("camera", {}) if isinstance(cfg, dict) else {}

    merged = dict(defaults)
    merged.update(
        {
            "static_image_mode": hand_tracker_cfg.get(
                "static_image_mode", defaults["static_image_mode"]
            ),
            "max_num_hands": hand_tracker_cfg.get(
                "max_num_hands", defaults["max_num_hands"]
            ),
            "min_detection_confidence": hand_tracker_cfg.get(
                "min_detection_confidence", defaults["min_detection_confidence"]
            ),
            "min_tracking_confidence": hand_tracker_cfg.get(
                "min_tracking_confidence", defaults["min_tracking_confidence"]
            ),
            "width": camera_cfg.get("width", defaults["width"]),
            "height": camera_cfg.get("height", defaults["height"]),
        }
    )
    return merged


class HandLandmarkTracker(HandLandmarkTracker):
    """Detect hands in an OpenCV BGR frame using MediaPipe Hands.

    Attributes:
        settings (dict): Effective ``hand_tracker``/``camera`` settings used to
            configure the MediaPipe Hands model.
    """

    def __init__(self, config_path: str = _DEFAULT_CONFIG_PATH) -> None:
        if not _MP_AVAILABLE:
            raise RuntimeError(
                "MediaPipe is required for hand tracking but could not be "
                f"imported: {_MP_IMPORT_ERROR!r}. Install it with "
                "`pip install mediapipe`."
            )

        self.settings = _load_hand_tracker_config(config_path)

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=bool(self.settings["static_image_mode"]),
            max_num_hands=int(self.settings["max_num_hands"]),
            min_detection_confidence=float(
                self.settings["min_detection_confidence"]
            ),
            min_tracking_confidence=float(
                self.settings["min_tracking_confidence"]
            ),
        )

    def process(self, cv_frame) -> Optional[HandFrame]:
        """Detect hands in a BGR frame and return a :class:`HandFrame`.

        Args:
            cv_frame: An OpenCV BGR image (numpy array).

        Returns:
            A :class:`HandFrame` with the 21 normalized landmarks for the first
            detected hand, or ``None`` when no hand is present. The frame is
            converted to RGB before being passed to MediaPipe as required.
        """
        if cv_frame is None:
            return None

        rgb_frame = cv2.cvtColor(cv_frame, cv2.COLOR_BGR2RGB)

        results = self._hands.process(rgb_frame)
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return None

        # Only the first detected hand is returned by this tracker.
        landmarks_mp = results.multi_hand_landmarks[0]
        handedness_mp = results.multi_handedness[0]

        landmarks: List[HandLandmark] = []
        for lm in landmarks_mp.landmark:
            landmarks.append(
                HandLandmark(
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    visibility=float(getattr(lm, "visibility", 1.0)),
                )
            )

        # MediaPipe handedness label is "Left" / "Right" (from the viewer's
        # perspective). Keep it as-is; the recognizer can flip as needed.
        label = str(getattr(handedness_mp, "label", "")) or None
        score = 0.0
        if handedness_mp and handedness_mp.classification:
            score = float(handedness_mp.classification[0].score or 0.0)

        import time

        return HandFrame(
            landmarks=landmarks,
            handedness=label,
            timestamp=time.time(),
            confidence=score,
        )

    def close(self) -> None:
        """Release MediaPipe Hands resources."""
        if getattr(self, "_hands", None) is not None:
            try:
                self._hands.close()
            except Exception:
                # Closing is best-effort; never let cleanup mask an error.
                pass
            self._hands = None
