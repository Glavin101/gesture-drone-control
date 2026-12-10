<img src="assets/icon.svg" width="64" height="64" alt="">

# Gesture Drone Control

Control a drone in real time using hand gestures, captured with a webcam and
processed through a computer-vision + ML pipeline. Wave your hand, the app
recognizes the gesture, maps it to a flight command, and sends it to the drone
over **MAVSDK (PX4)** or **ROS 2**.

Built in [T3 Code](https://t3.codes).

---

## What it does

The application reads frames from your webcam with OpenCV, extracts hand
landmarks with **MediaPipe**, classifies the gesture, and translates it into a
normalized `ControlCommand` (`pitch`, `roll`, `yaw`, `throttle`, `armed`,
`mode`). That command is streamed to the flight controller.

A **personalized calibration layer** optionally learns *your* specific way of
performing gestures and can override the generic classifier over time, making
control more reliable per user.

### Architecture

```
┌────────────┐   frame   ┌──────────────────┐  HandFrame  ┌──────────────────┐
│  Webcam     │ ───────▶ │ HandLandmarkTracker│ ─────────▶ │ GestureRecognizer │
│  (OpenCV)   │          │   (MediaPipe)      │            │                   │
└────────────┘           └──────────────────┘            └─────────┬─────────┘
                                                                    │ GestureResult
                                                                    ▼
                                        ┌─────────────────────────────────────┐
                                        │  PersonalizedCalibrator  (optional)  │
                                        │  predict() → override w/ user model  │
                                        └─────────────────────────────────────┘
                                                                    │ GestureResult
                                                                    ▼
                                        ┌──────────────────┐  ControlCommand  ┌───────────────┐
                                        │  ControlMapper   │ ───────────────▶ │ DroneController│
                                        └──────────────────┘                  │ (MAVSDK/ROS2) │
                                                                              └───────────────┘
                                                                                    │
                                                                                    ▼
                                                                              ┌───────────────┐
                                                                              │   PX4 / drone │
                                                                              └───────────────┘
```

The wiring lives in [`src/main.py`](src/main.py), which imports each module and
runs the real-time loop. If any module or dependency is missing (they are
developed in parallel on separate branches), the app prints a clear message and
falls back to **simulate mode** (prints / draws commands instead of flying).

## Stack

| Layer        | Technology                                             |
|--------------|--------------------------------------------------------|
| Vision       | [MediaPipe](https://google.github.io/mediapipe/)        |
| Capture / UI | OpenCV                                                  |
| ML / Calib.  | Python, scikit-learn (ONNX export)                     |
| Middleware   | ROS 2 (`rclpy`) — optional                             |
| Flight       | PX4 via [MAVSDK](https://mavsdk.mavlink.io/) — optional|

## Install

> Requires Python 3.9+.

```bash
git clone https://github.com/Glavin101/gesture-drone-control.git
cd gesture-drone-control

python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

The base requirements cover the vision and calibration pipeline. The PX4 and
ROS 2 integrations are optional:

```bash
# Optional: MAVSDK (PX4) backend
pip install mavsdk>=3.0.0

# Optional: ROS 2 backend — install the rclpy from your ROS 2 distribution,
# e.g. `sudo apt install ros-humble-rclpy`.
```

## Usage

```bash
# Run with a real camera + drone (falls back to simulate if PX4/ROS2 is missing)
python src/main.py

# Force simulation: no camera or drone needed, commands are printed/drawn
python src/main.py --simulate

# Extra options
python src/main.py --config config.yaml --log-level INFO --help
```

> Run `src/main.py` from the repository root so `config.yaml` and the
> `gesture_drone` package are found.

### Keyboard controls (in the live window)

| Key | Action                                  |
|-----|-----------------------------------------|
| `c` | Start guided personalized calibration    |
| `v` | Toggle visualization overlay            |
| `q` | Quit                                    |

## Gesture → Control mapping

The default, rule-based mapping (see `control_mapper.py`):

| Gesture       | Meaning             | Command                                    |
|---------------|---------------------|--------------------------------------------|
| `OPEN_PALM`   | Hover / hold        | Neutral attitude, disarm throttle           |
| `CLOSED_FIST` | Stop / brake        | Decelerate, hold position                   |
| `PINCH`       | Grab / engage       | Engage throttle                             |
| `POINT`       | Direction / move    | Steer pitch/roll in pointed direction       |
| `THUMBS_UP`   | Takeoff / arm       | Arm motors, climb                          |
| `THUMBS_DOWN` | Land / disarm       | Descend, then disarm                        |
| `VICTORY`     | Switch mode         | Cycle `ControlMode`                        |
| `NEUTRAL`     | No command          | Zero output                                |
| `UNKNOWN`     | Not recognized      | Last known command                         |

All command values are normalized to `[-1.0, 1.0]` and scaled by the
`control_mapper` limits in `config.yaml`.

## Personalized calibration (ML layer)

The generic classifier works for most users, but everyone gestures a little
differently. `calibration.py` trains a small neural network on labeled samples
**from your own hand**, so the system learns your specific mapping.

- Press `c` in the live window to start a guided calibration session.
- Follow the on-screen prompts: hold each gesture and press `SPACE` to capture
  samples, `ESC` to skip to the next gesture.
- Once `min_samples` samples are collected, the model is retrained via
  `calibrator.train()`.
- During normal operation, `calibrator.predict()` can override the generic
  gesture with your personalized one.
- The trained model is exported to `data/personal_model.onnx` (set in
  `config.yaml` under `calibration`).

Enable/disable it, and tune epochs / sample counts, in the `calibration`
section of `config.yaml`.

## Module layout

```
src/
├── main.py                         # OpenCV main loop, CLI, calibration mode
└── gesture_drone/
    ├── __init__.py
    ├── control_types.py            # shared dataclasses + interfaces (contracts)
    ├── hand_tracker.py             # MediaPipe landmark extraction
    ├── gesture_recognizer.py       # rule-based gesture classification
    ├── control_mapper.py           # GestureResult -> ControlCommand
    ├── calibration.py              # personalized NN (scikit-learn / ONNX)
    ├── px4_client.py               # MAVSDK PX4 backend
    ├── ros2_node.py                # ROS 2 node backend
    └── ros2/                       # ROS 2 package files
config.yaml                         # all runtime settings (per module)
spec/architecture.md                # interface contracts for parallel dev
requirements.txt                    # Python dependencies
tests/                              # per-module unit tests
data/                               # calibration samples + trained models
```

## Branch structure

This repo is developed by multiple independent agents in parallel, each owning
its own files and branch to avoid merge conflicts:

| Branch                | Owns                                          |
|-----------------------|-----------------------------------------------|
| `main`                | Shared scaffolding (contracts, config, docs)  |
| `feature/hand-tracking` | `hand_tracker.py`, `gesture_recognizer.py`  |
| `feature/control-mapping` | `control_mapper.py`                       |
| `feature/ros2-px4`    | `px4_client.py`, `ros2_node.py`, `ros2/`     |
| `feature/calibration` | `calibration.py`                              |
| `feature/main-app`    | `src/main.py`, `README.md`, `.gitignore`     |

Each agent reads `spec/architecture.md` and imports shared types from
`control_types.py` but touches only its owned files.

## Configuration

All settings live in `config.yaml`, namespaced per module (`camera`,
`hand_tracker`, `gesture_recognizer`, `control_mapper`, `calibration`,
`drone`, `app`). Edit it to change camera resolution, control limits,
calibration thresholds, or the drone backend/connection.

---

Created with [T3 Code](https://t3.codes).
