"""Unit tests for the personalized calibration layer.

Covers: sample accumulation, neural-network training on synthetic samples,
prediction of a known gesture, save/load round-trip, and the "predict before
training returns None" behavior.
"""
import sys

sys.path.insert(0, "src")

import os
import tempfile

import numpy as np
import pytest

from gesture_drone.calibration import PersonalizedCalibrator
from gesture_drone.control_types import Gesture


# --- Helpers to build separable synthetic feature vectors ---------------------
def _features_for(gesture: Gesture, noise: float = 0.0) -> list:
    """Build a simple 8-d feature vector that is distinct per gesture.

    Each gesture places a strong positive signal in its own feature dimension,
    which keeps the synthetic clusters cleanly separable so the tiny neural
    network can learn them reliably.
    """
    rng = np.random.default_rng(seed=1)
    feats = rng.normal(loc=0.0, scale=0.1, size=8)
    signal_dim = list(Gesture).index(gesture) % 8
    feats[signal_dim] += 5.0
    if noise:
        feats = feats + rng.normal(loc=0.0, scale=noise, size=8)
    return [float(v) for v in feats]


def _make_calibrator(tmp_path) -> PersonalizedCalibrator:
    """Build a calibrator pointed at an isolated temp directory."""
    cal = PersonalizedCalibrator()
    # Redirect persistence to a temp location to keep tests hermetic.
    cal.sample_dir = tmp_path / "samples"
    cal.model_path = tmp_path / "model.joblib"
    return cal


# --- Tests --------------------------------------------------------------------
def test_predict_before_training_returns_none(tmp_path):
    cal = _make_calibrator(tmp_path)
    assert cal.is_trained is False
    assert cal.predict(_features_for(Gesture.OPEN_PALM)) is None


def test_add_sample_persists_to_disk(tmp_path):
    cal = _make_calibrator(tmp_path)
    cal.add_sample(_features_for(Gesture.PINCH), Gesture.PINCH)
    assert cal.sample_count == 1

    samples_file = cal.sample_dir / "samples.json"
    assert samples_file.is_file(), "samples should be written to sample_dir"


def test_add_sample_validates_input(tmp_path):
    cal = _make_calibrator(tmp_path)
    with pytest.raises(ValueError):
        cal.add_sample([], Gesture.PINCH)
    with pytest.raises(ValueError):
        cal.add_sample(["not-a-number"], Gesture.PINCH)
    with pytest.raises(ValueError):
        cal.add_sample([1.0, 2.0], "pinch")  # not a Gesture


def test_train_and_predict_known_gesture(tmp_path):
    cal = _make_calibrator(tmp_path)
    # Add enough samples of a few classes to exceed min_samples.
    gestures = [Gesture.OPEN_PALM, Gesture.CLOSED_FIST, Gesture.PINCH]
    for _ in range(20):
        for g in gestures:
            cal.add_sample(_features_for(g), g)

    assert cal.sample_count >= cal.min_samples
    assert cal.train() is True, "should train once enough samples exist"
    assert cal.is_trained is True

    # Predict a clean sample of a known gesture; the separable synthetic
    # features make the correct prediction extremely likely.
    pred = cal.predict(_features_for(Gesture.PINCH))
    assert pred is not None
    assert pred == Gesture.PINCH


def test_train_requires_min_samples(tmp_path):
    cal = _make_calibrator(tmp_path)
    # Only one sample: below the threshold.
    cal.add_sample(_features_for(Gesture.POINT), Gesture.POINT)
    assert cal.sample_count < cal.min_samples
    assert cal.train() is False
    assert cal.is_trained is False


def test_save_load_round_trip(tmp_path):
    cal = _make_calibrator(tmp_path)
    gestures = [Gesture.THUMBS_UP, Gesture.THUMBS_DOWN, Gesture.VICTORY]
    for _ in range(20):
        for g in gestures:
            cal.add_sample(_features_for(g), g)
    assert cal.train() is True

    model_path = cal.model_path
    assert model_path.is_file(), "trained model should be persisted"

    # Load into a fresh calibrator and verify it predicts.
    fresh = _make_calibrator(tmp_path)
    fresh.load()
    assert fresh.is_trained is True
    assert fresh.sample_count == cal.sample_count

    pred = fresh.predict(_features_for(Gesture.THUMBS_UP))
    assert pred == Gesture.THUMBS_UP
