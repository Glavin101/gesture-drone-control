# Gesture Drone Control

Control a PX4 drone in real time using nothing but your hands. A webcam reads
your hand landmarks, a rule-based recognizer classifies your gestures, and a
personalized machine-learning layer learns *your* gesture mappings over time
so the controls adapt to the way you move. Commands are streamed to the
autopilot over ROS 2 and the MAVSDK (PX4) offboard interface.

## Highlights

- **Hands-only control** — pitch, roll, yaw, and throttle driven by hand
  position and gesture, no controller required.
- **Real-time pipeline** — OpenCV captures, MediaPipe tracks 21 hand landmarks
  per frame, and commands are published at configurable rate.
- **Personalized calibration** — a simple neural network learns your
  user-specific gesture-to-command mappings from guided calibration samples,
  so recognition becomes more accurate for *your* hand geometry over time.
- **Dual backends** — send commands to the drone through a PX4/MAVSDK client or
  a ROS 2 node (`/gesture_drone/cmd` topic).
- **Simulation mode** — run the full pipeline without hardware to test gesture
  recognition and mapping before you arm a real drone.

## How it works

```
                    ┌─────────────┐
 Webcam frame ─────►│   OpenCV    │
                    └─────┬───────┘
                          ▼
                    ┌─────────────┐      ┌──────────────────────────┐
                    │  MediaPipe  │─────►│  Rule-based Gesture      │
                    │ hand tracker│      │  Recognizer              │
                    └─────────────┘      └────────────┬─────────────┘
                                                      ▼
                                    ┌──────────────────────────────┐
                                    │  Personalized Calibrator     │
                                    │  (NN, learns your gestures)  │
                                    └──────────────┬───────────────┘
                                                   ▼
                    ┌─────────────┐      ┌──────────────────────────┐
                    │  Control    │◄─────│  GestureResult →         │
                    │  Mapper     │      │  ControlCommand          │
                    └─────┬───────┘      └──────────────────────────┘
                          ▼
                    ┌─────────────┐
                    │  Drone      │  ROS 2 node / MAVSDK (PX4 offboard)
                    │  Controller │
                    └─────────────┘
```

Each stage is an isolated module with a well-defined contract, so the pipeline
can be extended or swapped (e.g. a different camera source or a different
flight controller).

## Gesture → control mapping

| Gesture          | Effect                                        |
|------------------|-----------------------------------------------|
| 👍 Thumbs up     | Arm and ramp to hover                         |
| 👎 Thumbs down   | Disarm / land                                 |
| ✋ Open palm     | Hover / hold                                  |
| ✊ Closed fist   | Brake                                         |
| 🤏 Pinch         | Throttle (tighter pinch = more power)         |
| ☝️ Point         | Move — fingertip direction drives pitch/roll, hand height drives yaw |

All output axes are normalized to `[-1.0, 1.0]`, deadzone-filtered, and clamped
to the configured maximums for safe, smooth control.

## Personalized calibration

The `calibration` module collects labeled samples during a guided session
(press `c`, then hold each gesture on cue). When enough samples are gathered,
it retrains a small neural network (`MLPClassifier`) on your feature vectors.
Once trained, the model can override the rule-based guess with your personal
mapping, and it keeps improving as you add more samples. Models and samples are
persisted to `data/`.

## Stack

Python · OpenCV · MediaPipe · NumPy · scikit-learn (NN) · ROS 2 · PX4 / MAVSDK

## Installation

```bash
# Core dependencies (recognition + simulation)
pip install -r requirements.txt

# Optional: fly a real PX4 drone
pip install mavsdk
# ROS 2 node: install a ROS 2 distribution (e.g. Humble) to provide rclpy
```

> Python 3.8+ is recommended. MediaPipe requires a camera-capable platform.

## Usage

```bash
# Run in simulation mode (no drone needed)
python src/main.py --simulate

# Run with a live PX4 drone (reads connection from config.yaml)
python src/main.py
```

### Keyboard controls (in the live window)

| Key | Action                                  |
|-----|-----------------------------------------|
| `c` | Toggle guided calibration capture       |
| `v` | Toggle visualization overlay            |
| `q` | Quit                                    |

## Project layout

```
config.yaml                     All runtime settings (per module)
requirements.txt                Python dependencies
src/
  main.py                       OpenCV main loop wiring the pipeline
  gesture_drone/
    control_types.py            Shared types + interface contracts
    hand_tracker.py             MediaPipe hand-landmark tracking
    gesture_recognizer.py       Rule-based gesture classification
    control_mapper.py           GestureResult → ControlCommand
    calibration.py              Personalized NN calibration layer
    px4_client.py               MAVSDK / PX4 offboard controller
    ros2_node.py                ROS 2 node (subscribes /gesture_drone/cmd)
    ros2/                       ROS 2 package (gesture_drone_control)
tests/                          Unit tests per module
spec/architecture.md            Module contracts
```

## Configuration

Everything is tunable through `config.yaml` — camera settings, recognition
thresholds, command limits and deadzone, calibration model/sample paths, the
drone backend and connection string, and ROS 2 topic names. See the file for
documented options.

## License

This project is provided for personal and educational use. See the repository
for license details.
