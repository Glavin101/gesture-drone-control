"""Gesture Drone Control - main application entry point.

This module ties the independent pipeline modules together into a single
real-time OpenCV loop:

    OpenCV camera frame
       -> HandLandmarkTracker.process(frame)          -> HandFrame
       -> GestureRecognizer.recognize(hand)           -> GestureResult
       -> PersonalizedCalibrator.predict(hand)        -> optional override
       -> ControlMapper.map_gesture(result)           -> ControlCommand
       -> DroneController.send_command(cmd)           -> PX4 (ROS 2 / MAVSDK)

Modules are imported gracefully: if MediaPipe, a backend, or one of the
pipeline modules is missing (they are developed in parallel on separate
branches), the app prints a clear message and falls back to ``--simulate``
mode, which prints/draws commands instead of flying a real drone.

Run:
    python src/main.py                 # real camera + drone (or simulate fallback)
    python src/main.py --simulate      # force simulation (no drone required)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Shared contract types are always available (owned by the scaffolding).
# ---------------------------------------------------------------------------
from gesture_drone.control_types import (
    ControlCommand,
    ControlMode,
    Gesture,
    GestureResult,
    HandFrame,
)

# ---------------------------------------------------------------------------
# Graceful imports of the pipeline modules (developed on their own branches).
# Each is optional so the app degrades to simulation when it is unavailable.
# ---------------------------------------------------------------------------

logger = logging.getLogger("gesture_drone.main")

try:  # pragma: no cover - depends on local install
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:  # pragma: no cover - depends on local install
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:  # pragma: no cover - depends on local install
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def _optional_import(module_name: str):
    """Try to import ``module_name``, returning the module or ``None``.

    Pipeline modules are developed in parallel and may not be present yet, so
    the main app treats them as optional and degrades gracefully.
    """
    try:
        return __import__(f"gesture_drone.{module_name}", fromlist=["*"])
    except ImportError as exc:  # pragma: no cover - depends on parallel branches
        logger.warning(
            "Pipeline module 'gesture_drone.%s' not available (%s); "
            "continuing in degraded mode.",
            module_name,
            exc,
        )
        return None


# Load the optional pipeline modules once.
hand_tracker_mod = _optional_import("hand_tracker")
gesture_recognizer_mod = _optional_import("gesture_recognizer")
control_mapper_mod = _optional_import("control_mapper")
calibration_mod = _optional_import("calibration")
px4_client_mod = _optional_import("px4_client")
ros2_node_mod = _optional_import("ros2_node")

# Convenience flags describing which parts of the pipeline are present.
HAS_HAND_TRACKING = hand_tracker_mod is not None
HAS_RECOGNIZER = gesture_recognizer_mod is not None
HAS_MAPPER = control_mapper_mod is not None
HAS_CALIBRATION = calibration_mod is not None
HAS_DRONE = px4_client_mod is not None or ros2_node_mod is not None
HAS_VISION = cv2 is not None and np is not None


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> Dict:
    """Load ``config.yaml`` and return it as a dict.

    Falls back to an empty dict with a clear warning if PyYAML is missing or
    the file cannot be parsed.
    """
    if yaml is None:  # pragma: no cover
        logger.warning("PyYAML not installed; using empty configuration.")
        return {}
    try:
        with config_path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError) as exc:  # pragma: no cover
        logger.warning("Could not load config from %s: %s", config_path, exc)
        return {}


# ---------------------------------------------------------------------------
# Backend selection / drone controller
# ---------------------------------------------------------------------------

class SimulatedDrone:
    """A no-hardware drone backend used in ``--simulate`` mode.

    ``connect()`` always succeeds; ``send_command`` logs the command so the
    user can see exactly what would be sent to PX4.
    """

    def __init__(self, visualize: bool) -> None:
        self._visualize = visualize

    def connect(self) -> bool:
        logger.info("[SIM] Simulated drone connected (no hardware).")
        return True

    def send_command(self, command: ControlCommand) -> bool:
        if not self._visualize:
            logger.info("[SIM] %s", _format_command(command))
        return True

    def close(self) -> None:
        logger.info("[SIM] Simulated drone disconnected.")


def _format_command(cmd: ControlCommand) -> str:
    """Human-readable string for a ControlCommand (used in simulate mode)."""
    return (
        f"pitch={cmd.pitch:+.2f} roll={cmd.roll:+.2f} yaw={cmd.yaw:+.2f} "
        f"throttle={cmd.throttle:+.2f} armed={cmd.armed} mode={cmd.mode.value}"
    )


def build_drone(backend: str, config: Dict, visualize: bool):
    """Construct a real or simulated drone controller.

    Returns a tuple ``(controller, is_simulated)``. Tries the configured real
    backend first; if it cannot be imported or connected, falls back to the
    simulated drone (so the app always runs).
    """
    if px4_client_mod is not None and backend == "px4":
        try:
            controller = px4_client_mod.DroneController(
                connection=config.get("drone", {}).get("connection", "udp://:14540")
            )
            if controller.connect():
                logger.info("Connected to PX4 via MAVSDK.")
                return controller, False
            logger.warning("PX4 backend present but failed to connect; simulating.")
        except Exception as exc:  # pragma: no cover - depends on MAVSDK
            logger.warning("PX4 backend error (%s); simulating.", exc)
    elif ros2_node_mod is not None and backend == "ros2":
        try:
            controller = ros2_node_mod.DroneController(
                package=config.get("drone", {}).get("ros2_package"),
                node=config.get("drone", {}).get("ros2_node"),
                topic=config.get("drone", {}).get("ros2_topic"),
            )
            if controller.connect():
                logger.info("Connected via ROS 2 node.")
                return controller, False
            logger.warning("ROS 2 backend present but failed to connect; simulating.")
        except Exception as exc:  # pragma: no cover - depends on rclpy
            logger.warning("ROS 2 backend error (%s); simulating.", exc)
    else:
        logger.warning(
            "Drone backend '%s' is not installed; running in simulate mode.",
            backend,
        )

    return SimulatedDrone(visualize), True


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------

# A small set of gestures used to collect personalized calibration samples.
CALIBRATION_GESTURE_SET: List[Gesture] = [
    Gesture.OPEN_PALM,
    Gesture.CLOSED_FIST,
    Gesture.THUMBS_UP,
    Gesture.THUMBS_DOWN,
    Gesture.POINT,
]


def _collect_calibration(
    calibrator,
    tracker,
    recognizer,
    cap,
    visualize: bool,
    cfg_calib: Dict,
) -> None:
    """Collect labeled samples from the user and retrain the personal model.

    Prompts the user to hold each gesture in ``CALIBRATION_GESTURE_SET`` and
    presses a key to record. Once ``min_samples`` are collected the personal
    model is retrained via ``calibrator.train(...)``.
    """
    min_samples = int(cfg_calib.get("min_samples", 30))
    if cap is None:
        print("No camera available; cannot collect calibration samples.")
        return
    logger.info(
        "Calibration mode: hold each prompted gesture. Press SPACE to capture, "
        "ESC to finish this gesture."
    )
    for gesture in CALIBRATION_GESTURE_SET:
        captured = 0
        print(f"\n>>> Hold gesture: {gesture.value.upper()} (SPACE=capture, ESC=next)")
        while captured < min_samples:
            ok, frame = cap.read()
            if not ok:
                continue
            hand = tracker.process(frame)
            if hand is not None:
                result = recognizer.recognize(hand)
                # Record the *intended* label so the model learns the user's
                # specific way of performing this gesture.
                calibrator.add_sample(
                    features=result.raw_features if result.raw_features else [],
                    label=gesture,
                )
                captured += 1
            if visualize and cv2 is not None:
                _draw_status(frame, f"Calibrating {gesture.value}... {captured}/{min_samples}")
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC -> skip to next gesture
                    break
            else:
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC -> skip to next gesture
                    break
            time.sleep(0.03)
        print(f"Captured {captured} samples for '{gesture.value}'.")
    logger.info("Retraining personalized model with %d samples.", min_samples)
    calibrator.train()
    logger.info("Personalized calibration complete.")


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _draw_status(frame, text: str, color: Tuple[int, int, int] = (0, 255, 0)) -> None:
    """Draw a small status line in the top-left corner of the frame."""
    if cv2 is None:
        return
    cv2.putText(
        frame,
        text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )


def _draw_command(frame, cmd: ControlCommand) -> None:
    """Render the current ControlCommand as an overlay bar."""
    if cv2 is None:
        return
    h, w = frame.shape[:2]
    text = _format_command(cmd)
    cv2.putText(
        frame,
        f"CMD [{cmd.source}]: {text}",
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )
    # Simple armed indicator.
    color = (0, 255, 0) if cmd.armed else (0, 0, 255)
    cv2.circle(frame, (w - 30, 30), 10, color, -1)
    cv2.putText(
        frame,
        "ARMED" if cmd.armed else "DISARMED",
        (w - 120, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> int:
    """Run the real-time gesture-control loop. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="gesture-drone",
        description="Real-time gesture-controlled drone (OpenCV + MediaPipe + PX4).",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run the pipeline without a real drone (print/draw commands).",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override the log level (DEBUG, INFO, WARNING, ERROR).",
    )
    args = parser.parse_args()

    # --- Logging ---------------------------------------------------------
    cfg = load_config(Path(args.config))
    log_level = (args.log_level or cfg.get("app", {}).get("log_level", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    app_cfg = cfg.get("app", {})
    visualize = bool(app_cfg.get("visualize", True))

    # --- Optional dependencies ------------------------------------------
    if not HAS_VISION:
        print("OpenCV and/or numpy are not installed. Install with:")
        print("    pip install -r requirements.txt")
        print("Falling back to text-only simulate mode.")
        visualize = False

    # --- Pipeline modules ------------------------------------------------
    if not HAS_HAND_TRACKING or not HAS_RECOGNIZER:
        print(
            "Hand tracking / recognition modules are not available yet "
            "(developed in parallel). Running in simulate mode."
        )
    tracker = hand_tracker_mod.HandLandmarkTracker(cfg.get("hand_tracker", {})) if HAS_HAND_TRACKING else None
    recognizer = (
        gesture_recognizer_mod.GestureRecognizer(cfg.get("gesture_recognizer", {}))
        if HAS_RECOGNIZER
        else None
    )
    mapper = (
        control_mapper_mod.ControlMapper(cfg.get("control_mapper", {}))
        if HAS_MAPPER
        else None
    )

    calibrator = None
    cfg_calib = cfg.get("calibration", {})
    calibration_enabled = bool(cfg_calib.get("enabled", True)) and HAS_CALIBRATION
    if calibration_enabled:
        try:
            calibrator = calibration_mod.PersonalizedCalibrator(
                model_path=cfg_calib.get("model_path", "data/personal_model.onnx"),
                sample_dir=cfg_calib.get("sample_dir", "data/samples"),
                epochs=int(cfg_calib.get("epochs", 50)),
                learning_rate=float(cfg_calib.get("learning_rate", 0.01)),
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not initialise calibrator: %s", exc)
            calibrator = None
    else:
        logger.info("Personalized calibration is disabled or unavailable.")

    # --- Drone backend ---------------------------------------------------
    force_simulate = args.simulate
    drone_cfg = cfg.get("drone", {})
    backend = str(drone_cfg.get("backend", "px4"))
    if force_simulate or not HAS_DRONE:
        logger.info("Running in simulate mode (no drone hardware).")
        controller, simulated = SimulatedDrone(visualize), True
    else:
        controller, simulated = build_drone(backend, cfg, visualize)

    # --- Camera ----------------------------------------------------------
    camera_cfg = cfg.get("camera", {})
    cap = None
    if HAS_VISION:
        cap = cv2.VideoCapture(int(camera_cfg.get("device_index", 0)))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera_cfg.get("width", 640)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera_cfg.get("height", 480)))
        if not cap.isOpened():
            print("Could not open camera device. Falling back to simulate mode.")
            cap = None
            if not force_simulate:
                controller, simulated = SimulatedDrone(visualize), True

    if cap is None and not force_simulate:
        # No camera either -> simulate with synthetic frames is complex; just log.
        logger.info("No camera available; commands will be printed only.")

    # --- Keyboard state ---------------------------------------------------
    calibrating = False

    print("\n=== Gesture Drone Control ===")
    print(f"  Backend: {'SIMULATED' if simulated else backend.upper()}")
    print(f"  Calibration: {'ENABLED' if calibrator else 'disabled'}")
    print("  Controls:")
    print("    [c] toggle calibration capture")
    print("    [v] toggle visualization")
    print("    [q] quit")
    print("=" * 40)

    try:
        _run_loop(
            cap=cap,
            tracker=tracker,
            recognizer=recognizer,
            mapper=mapper,
            calibrator=calibrator,
            calibration_enabled=calibration_enabled,
            controller=controller,
            visualize=visualize,
            cfg_calib=cfg_calib,
            state={"calibrating": calibrating},
        )
    finally:
        if cap is not None:
            cap.release()
        if cv2 is not None:
            cv2.destroyAllWindows()
        if calibrator is not None:
            try:
                calibrator.close()
            except Exception:  # pragma: no cover
                pass
        try:
            controller.close()
        except Exception:  # pragma: no cover
            pass

    return 0


def _run_loop(
    cap,
    tracker,
    recognizer,
    mapper,
    calibrator,
    calibration_enabled: bool,
    controller,
    visualize: bool,
    cfg_calib: Dict,
    state: Dict,
) -> None:
    """The steady-state loop: read a frame, infer, map, and send a command."""
    prev_time = time.time()
    fps = 0.0

    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                logger.warning("Could not read frame from camera; retrying...")
                time.sleep(0.05)
                continue
        else:
            # No camera: keep the loop alive so keyboard controls still work.
            frame = None
            time.sleep(0.05)

        cmd: Optional[ControlCommand] = None
        hand: Optional[HandFrame] = None

        if tracker is not None and frame is not None:
            hand = tracker.process(frame)
            if hand is not None and recognizer is not None:
                result = recognizer.recognize(hand)
                # Optional personalized override learned by the calibrator.
                if calibrator is not None:
                    try:
                        override = calibrator.predict(hand)
                        if override is not None:
                            result = override
                    except Exception as exc:  # pragma: no cover
                        logger.debug("Calibrator.predict failed: %s", exc)

                if mapper is not None:
                    cmd = mapper.map_gesture(result)
                    controller.send_command(cmd)

        # --- Visualization / overlays -----------------------------------
        if visualize and cv2 is not None and frame is not None:
            if hand is not None:
                # Draw the landmark skeleton if the tracker provides a helper.
                try:
                    tracker.draw(frame, hand)
                except (AttributeError, TypeError):
                    pass
            if cmd is not None:
                _draw_command(frame, cmd)

            _draw_status(frame, f"FPS: {fps:5.1f} | [c] calibrate [v] viz [q] quit")

            cv2.imshow("Gesture Drone Control", frame)
            key = cv2.waitKey(1) & 0xFF
        else:
            # Text-only / no-camera path: still honour keyboard input.
            key = cv2.waitKey(1) & 0xFF if cv2 is not None else 0

        # --- Keyboard controls ------------------------------------------
        if key == ord("q"):
            print("Quit requested.")
            break
        elif key == ord("c"):
            if calibrator is not None:
                print("Starting guided calibration...")
                _collect_calibration(
                    calibrator, tracker, recognizer, cap, visualize, cfg_calib
                )
            else:
                print("Calibration is disabled or unavailable.")
        elif key == ord("v"):
            visualize = not visualize
            print(f"Visualization {'ON' if visualize else 'OFF'}.")

        # --- FPS update ---------------------------------------------------
        now = time.time()
        if now - prev_time > 0.0:
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
        prev_time = now


if __name__ == "__main__":
    sys.exit(main())
