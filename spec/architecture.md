# Gesture Drone Control — Architecture & Module Contracts

This document defines the interface contracts so the project can be developed
by multiple independent agents in parallel, each owning its own files and
branch. **Do not redefine types already in `src/gesture_drone/control_types.py`** —
import them instead.

## Data flow

```
OpenCV camera frame
   -> HandLandmarkTracker.process(frame)  -> HandFrame
   -> GestureRecognizer.recognize(hand)   -> GestureResult
   -> ControlMapper.map_gesture(result)   -> ControlCommand
   -> DroneController.send_command(cmd)   -> PX4 (via ROS 2 / MAVSDK)

PersonalizedCalibrator learns user-specific gesture->command mappings and
updates GestureRecognizer / ControlMapper over time.
```

## Shared types (`control_types.py`)

- `Gesture` enum: `OPEN_PALM, CLOSED_FIST, PINCH, POINT, THUMBS_UP, THUMBS_DOWN, VICTORY, NEUTRAL, UNKNOWN`
- `ControlMode` enum: `OFFBOARD, POSITION, ALTITUDE, MANUAL`
- `HandLandmark(x, y, z, visibility)` — normalized coords
- `HandFrame(landmarks, handedness, timestamp, confidence)`
- `GestureResult(gesture, confidence, landmarks, raw_features)`
- `ControlCommand(pitch, roll, yaw, throttle, armed, mode, source)` — all in [-1.0, 1.0]

## Module ownership (one agent per module / branch)

| Branch | Files owned | Responsibility |
|--------|-------------|----------------|
| `feature/hand-tracking` | `src/gesture_drone/hand_tracker.py`, `src/gesture_drone/gesture_recognizer.py`, `tests/test_hand_tracking.py` | MediaPipe landmark extraction + rule-based gesture classification |
| `feature/control-mapping` | `src/gesture_drone/control_mapper.py`, `tests/test_control_mapping.py` | Map `GestureResult` -> `ControlCommand` |
| `feature/ros2-px4` | `src/gesture_drone/ros2_node.py`, `src/gesture_drone/px4_client.py`, `src/gesture_drone/ros2/` package, `tests/test_ros2.py` | Send commands to PX4 via ROS 2 / MAVSDK |
| `feature/calibration` | `src/gesture_drone/calibration.py`, `tests/test_calibration.py` | Personalized NN that learns user-specific mappings over time |
| `feature/main-app` | `src/main.py`, `README.md`, `.gitignore` | OpenCV main loop wiring it all together + docs |

Each agent works ONLY in its own branch and touches ONLY its owned files
(plus imports from `control_types.py` and reads `config.yaml`). This avoids
merge conflicts.
