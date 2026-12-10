"""Personalized calibration layer for user-specific gesture mappings.

This module implements an optional ML layer that learns *user-specific*
gesture mappings over time. It wraps a simple neural network
(:class:`sklearn.neural_network.MLPClassifier`) which is trained on labeled
``raw_features`` samples captured from the hand-tracking / gesture-recognition
pipeline. Once trained, it can predict a :class:`Gesture` for features the
rule-based recognizer may not handle well, so the system adapts to an
individual user's gestures.

Configuration is read from ``config.yaml`` under the ``calibration`` key::

    calibration:
      enabled: true
      model_path: "data/personal_model.onnx"
      sample_dir: "data/samples"
      epochs: 50
      learning_rate: 0.01
      min_samples: 30

If scikit-learn is not installed the calibrator fails informatively by
raising an :class:`ImportError` when constructed with ``enabled=True``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from .control_types import Gesture

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependencies (scikit-learn + joblib). Imported lazily so the
# module can still be imported when the ML stack is missing.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - environment dependent
    from sklearn.neural_network import MLPClassifier
    from sklearn.utils.class_weight import compute_class_weight

    import joblib

    _SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    _SKLEARN_AVAILABLE = False
    MLPClassifier = None  # type: ignore[assignment]
    compute_class_weight = None  # type: ignore[assignment]
    joblib = None  # type: ignore[assignment]


# Filenames used for persisting calibration data inside ``sample_dir``.
_SAMPLES_FILE = "samples.json"
_MODEL_FILE = "model.joblib"


class PersonalizedCalibrator:
    """Learns user-specific gesture mappings via a simple neural network.

    The calibrator accumulates labeled ``raw_features`` -> :class:`Gesture`
    samples, retrains a small :class:`MLPClassifier` once enough samples are
    available, and persists / reloads both the samples and the trained model
    so learning survives across runs.

    If the model is not yet trained (or prediction fails), :meth:`predict`
    returns ``None`` so the caller can fall back to rule-based recognition.
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        """Build a calibrator, reading settings from ``config.yaml``.

        Args:
            config_path: Optional explicit path to a ``config.yaml``. When
                omitted the calibrator searches the working directory and the
                repository root for a file named ``config.yaml``.
        """
        self.config = self._load_config(config_path)
        self.enabled = bool(self.config.get("enabled", True))
        self.model_path = Path(self.config.get("model_path", "data/personal_model.onnx"))
        self.sample_dir = Path(self.config.get("sample_dir", "data/samples"))
        self.epochs = int(self.config.get("epochs", 50))
        self.learning_rate = float(self.config.get("learning_rate", 0.01))
        self.min_samples = int(self.config.get("min_samples", 30))

        if self.enabled and not _SKLEARN_AVAILABLE:
            raise ImportError(
                "PersonalizedCalibrator requires scikit-learn and joblib, but they "
                "are not installed. Install them (e.g. 'pip install scikit-learn') "
                "or set calibration.enabled=false in config.yaml to disable the "
                "personalized calibration layer."
            )

        # In-memory accumulation of (features, gesture) training samples.
        self._samples: List[tuple] = []

        # The trained model, the gesture labels it was fitted on, and the
        # expected feature dimensionality.
        self._model = None
        self._labels: Optional[np.ndarray] = None
        self._n_features: Optional[int] = None

        # Reload previously persisted samples and model (if any).
        self.load()

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _candidate_config_paths(config_path: Optional[str]) -> List[Path]:
        """Return a list of candidate ``config.yaml`` locations, most likely first."""
        candidates: List[Path] = []
        if config_path:
            candidates.append(Path(config_path))

        candidates.append(Path("config.yaml"))  # relative to the CWD
        # Relative to this module's location -> repository root.
        try:
            module_file = Path(__file__).resolve()
            candidates.append(module_file.parents[2] / "config.yaml")
        except (IndexError, AttributeError):  # pragma: no cover
            pass
        return candidates

    @classmethod
    def _load_config(cls, config_path: Optional[str]) -> dict:
        """Locate and parse ``config.yaml``, falling back to safe defaults.

        The calibrator only needs the ``calibration`` section; any other keys
        are ignored. If no config file is found (or it is malformed), the
        defaults are used so the module degrades gracefully.
        """
        defaults = {
            "enabled": True,
            "model_path": "data/personal_model.onnx",
            "sample_dir": "data/samples",
            "epochs": 50,
            "learning_rate": 0.01,
            "min_samples": 30,
        }

        for candidate in cls._candidate_config_paths(config_path):
            if candidate.is_file():
                try:
                    import yaml  # local import: PyYAML is optional at import time
                except ImportError:  # pragma: no cover
                    logger.warning(
                        "config.yaml found but PyYAML is not installed; using defaults."
                    )
                    return defaults
                try:
                    with candidate.open("r", encoding="utf-8") as fh:
                        raw = yaml.safe_load(fh) or {}
                    calibration = raw.get("calibration") or {}
                    if isinstance(calibration, dict):
                        merged = dict(defaults)
                        merged.update({k: v for k, v in calibration.items()})
                        logger.info("Loaded calibration config from %s", candidate)
                        return merged
                except (OSError, yaml.YAMLError) as exc:
                    logger.warning("Failed to read config %s: %s", candidate, exc)
                break  # config file existed; stop searching even if unreadable
            else:
                logger.debug("Config candidate not found: %s", candidate)

        logger.warning(
            "No config.yaml found; using default calibration settings."
        )
        return defaults

    # ------------------------------------------------------------------
    # Sample accumulation
    # ------------------------------------------------------------------
    def add_sample(self, features: List[float], gesture: Gesture) -> None:
        """Accumulate and persist a single labeled calibration sample.

        Args:
            features: The ``raw_features`` list from a
                :class:`~gesture_drone.control_types.GestureResult`. Must be a
                non-empty, finite, numeric sequence.
            gesture: The ground-truth :class:`Gesture` this feature vector
                represents.

        Raises:
            ValueError: If ``features`` is empty or not numeric, or if
                ``gesture`` is not a :class:`Gesture`.
        """
        if not isinstance(gesture, Gesture):
            raise ValueError(
                f"gesture must be a Gesture enum member, got {gesture!r}"
            )

        try:
            feature_vec = [float(v) for v in features]
        except (TypeError, ValueError):
            raise ValueError(f"features must be numeric, got {features!r}") from None

        if not feature_vec:
            raise ValueError("features must be a non-empty list of numbers")

        if not all(np.isfinite(feature_vec)):
            raise ValueError("features must be finite numbers (no NaN/inf)")

        self._samples.append((feature_vec, gesture))
        self._save_samples()
        logger.debug(
            "Added calibration sample for %s (total=%d)", gesture.value, len(self._samples)
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self) -> bool:
        """Retrain the neural network on accumulated samples.

        Training only runs if at least ``calibration.min_samples`` samples have
        been collected. Class imbalance is handled with ``class_weight`` so
        rare gestures are not ignored. On success the model is persisted.

        Returns:
            ``True`` if the model was (re)trained and saved, ``False`` if there
            were not enough samples or scikit-learn is unavailable.
        """
        if not self.enabled:
            logger.info("Calibration disabled; skipping training.")
            return False

        if not _SKLEARN_AVAILABLE:
            logger.warning("scikit-learn unavailable; cannot train.")
            return False

        if len(self._samples) < self.min_samples:
            logger.info(
                "Not enough samples to train (%d/%d).",
                len(self._samples),
                self.min_samples,
            )
            return False

        try:
            X, y = self._to_arrays()
        except ValueError as exc:
            logger.warning("Could not build training data: %s", exc)
            return False

        # Remember feature dimensionality for consistent predictions.
        self._n_features = int(X.shape[1])

        # Use class_weight to mitigate class imbalance: sklearn derives per-class
        # weights from the class distribution automatically.
        model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=self.epochs,
            learning_rate_init=self.learning_rate,
            early_stopping=False,
            random_state=42,
            class_weight="balanced",
        )
        model.fit(X, y)

        self._model = model
        # ``MLPClassifier`` internally label-encodes the string class labels
        # and ``predict`` returns the *encoded* class index into ``classes_``.
        # Preserve the unique gesture classes so we can map those indices back
        # to Gesture enum members.
        self._labels = np.array(
            [c if isinstance(c, Gesture) else str(c) for c in model.classes_],
            dtype=object,
        )
        logger.info(
            "Trained personalized calibrator on %d samples (%d classes).",
            len(self._samples),
            len(np.unique(self._labels)),
        )

        self.save()
        return True

    def _to_arrays(self) -> tuple:
        """Convert accumulated samples to feature/label arrays.

        Raises:
            ValueError: If samples have inconsistent feature dimensionality or
                no valid features.
        """
        if not self._samples:
            raise ValueError("No calibration samples available.")

        first_dim = len(self._samples[0][0])
        for features, _ in self._samples:
            if len(features) != first_dim:
                raise ValueError(
                    "Inconsistent feature dimensionality across samples "
                    f"({first_dim} != {len(features)})."
                )

        X = np.array([f for f, _ in self._samples], dtype=np.float64)
        labels = np.array([g.value for _, g in self._samples], dtype=object)
        return X, labels

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, features: List[float]) -> Optional[Gesture]:
        """Predict the :class:`Gesture` for ``features``.

        Args:
            features: The ``raw_features`` vector to classify.

        Returns:
            The predicted :class:`Gesture` if the model is trained and the
            feature dimensionality matches, otherwise ``None``.
        """
        if self._model is None:
            return None

        try:
            feature_vec = np.asarray([float(v) for v in features], dtype=np.float64)
        except (TypeError, ValueError):
            return None

        if feature_vec.ndim != 1 or feature_vec.size == 0:
            return None

        if self._n_features is not None and feature_vec.shape[0] != self._n_features:
            logger.debug(
                "Feature dim mismatch (got %d, expected %d).",
                feature_vec.shape[0],
                self._n_features,
            )
            return None

        try:
            raw = self._model.predict([feature_vec.tolist()])[0]
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Prediction failed: %s", exc)
            return None

        return self._decode_prediction(raw)

    def _decode_prediction(self, raw) -> Optional[Gesture]:
        """Convert a raw model prediction into a Gesture enum member.

        ``MLPClassifier`` returns the *original* class label (a string such as
        ``"open_palm"``) on most sklearn versions, but some versions / backends
        return an encoded integer index into ``classes_``. We defensively
        handle both.

        Args:
            raw: The raw prediction produced by the model.

        Returns:
            The corresponding :class:`Gesture`, or ``None`` if it cannot be
            decoded.
        """
        # Case 1: the model returned a plain Gesture value string.
        if isinstance(raw, str):
            try:
                return Gesture(raw)
            except ValueError:
                return None

        # Case 2: the model returned an encoded index into ``classes_``.
        if self._labels is None:
            return None
        try:
            idx = int(raw)
        except (TypeError, ValueError):
            return None
        if idx < 0 or idx >= len(self._labels):
            return None
        value = self._labels[idx]
        try:
            return Gesture(value)
        except ValueError:
            return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self) -> None:
        """Persist the trained model (via joblib) and the raw samples.

        The model is written to ``calibration.model_path`` (joblib is used for
        simplicity); samples are written to ``samples.json`` inside
        ``calibration.sample_dir``.
        """
        if not self.enabled:
            return

        # Always save the raw samples (so learning is not lost).
        self._save_samples()

        # Persist the trained model if one exists.
        if self._model is None:
            logger.debug("No trained model to save.")
            return

        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            # Store the model plus metadata needed for prediction.
            payload = {
                "model": self._model,
                "labels": list(self._labels) if self._labels is not None else None,
                "n_features": self._n_features,
            }
            joblib.dump(payload, str(self.model_path))
            logger.info("Saved personalized model to %s", self.model_path)
        except OSError as exc:
            logger.warning("Could not save model to %s: %s", self.model_path, exc)

    def load(self) -> None:
        """Reload previously persisted samples and trained model.

        Sample data is always loaded (if present). The model is only restored
        when the persisted payload is well formed and scikit-learn is present.
        """
        # Load accumulated samples first.
        samples_file = self.sample_dir / _SAMPLES_FILE
        if samples_file.is_file():
            try:
                with samples_file.open("r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                self._samples = []
                for entry in raw:
                    features = [float(v) for v in entry["features"]]
                    gesture = Gesture(entry["gesture"])
                    self._samples.append((features, gesture))
                logger.info(
                    "Loaded %d calibration samples from %s", len(self._samples), samples_file
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.warning("Could not load samples from %s: %s", samples_file, exc)

        # Load the trained model if available.
        if not _SKLEARN_AVAILABLE:
            return

        if not self.model_path.is_file():
            return

        try:
            payload = joblib.load(str(self.model_path))
            if not isinstance(payload, dict):
                logger.warning("Unexpected model payload in %s; ignoring.", self.model_path)
                return
            self._model = payload.get("model")
            labels = payload.get("labels")
            self._labels = np.asarray(labels, dtype=object) if labels is not None else None
            self._n_features = payload.get("n_features")
            logger.info("Loaded personalized model from %s", self.model_path)
        except Exception as exc:  # noqa: BLE001 - defensive
            logger.warning("Could not load model from %s: %s", self.model_path, exc)

    def _save_samples(self) -> None:
        """Write accumulated samples to ``samples.json`` under ``sample_dir``."""
        try:
            self.sample_dir.mkdir(parents=True, exist_ok=True)
            payload = [
                {"features": list(features), "gesture": gesture.value}
                for features, gesture in self._samples
            ]
            samples_file = self.sample_dir / _SAMPLES_FILE
            with samples_file.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
        except OSError as exc:
            logger.warning("Could not save samples to %s: %s", self.sample_dir, exc)

    # ------------------------------------------------------------------
    # Introspection helpers (handy for the main app / tests)
    # ------------------------------------------------------------------
    @property
    def is_trained(self) -> bool:
        """``True`` if the model has been trained and can make predictions."""
        return self._model is not None

    @property
    def sample_count(self) -> int:
        """Number of accumulated calibration samples."""
        return len(self._samples)
