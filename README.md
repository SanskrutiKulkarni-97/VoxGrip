# VoxGrip

**Voice-controlled robotic hand**: say *"grab the bottle"* and VoxGrip turns your speech into a command, finds the object with a camera, works out the finger and wrist movements, and confirms out loud. Speech recognition runs fully **offline**.

This repo is the hardware-free prototype of the software pipeline: servo movements are simulated and printed, so it runs on any laptop with a mic and a webcam.

## Pipeline

```
Microphone → Vosk (offline speech-to-text) → intent parser
          → YOLO11 object detection (for grab/pick commands)
          → arm controller → simulated servos (5 fingers + wrist)
          → spoken feedback (pyttsx3)
```

## Voice commands

| Say | What happens |
|---|---|
| "Open the hand" / "Close the hand" | Opens or closes all five fingers |
| "Grab the bottle", "Pick up the cup" | Checks the camera for the object, then grips it |
| "Release object" | Opens the hand |
| "Rotate wrist left" / "right", "Center wrist" | Moves the wrist servo |
| "Stop" | Emergency stop, checked before any other command |

Graspable targets: 15 everyday objects from the COCO classes (bottle, cup, bowl, phone, book, apple, and more).

## Tech stack

Python · Vosk · Ultralytics YOLO11 · OpenCV · sounddevice · pyttsx3 · NumPy

## Run it

```bash
git clone https://github.com/SanskrutiKulkarni-97/VoxGrip.git
cd VoxGrip
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. Download **vosk-model-small-en-us-0.15** from the [Vosk models page](https://alphacephei.com/vosk/models) and extract it into `models/` so the path is `models/vosk-model-small-en-us-0.15`.
2. Run `python main.py`. The YOLO11 weights download automatically on the first run.

## Next step: real hardware

The `SimulatedArm` class is the only part that changes. It will be replaced by PCA9685-driven servo control (MG996R / RDS3115 servos), with the rest of the pipeline staying the same.

## Troubleshooting

- **Microphone not picked up:** check the default input device in your OS sound settings.
- **Camera won't open:** set `CAMERA_INDEX = 1` in `main.py`.
- **Vosk error:** the extracted folder name must match `VOSK_MODEL_PATH` exactly.
- **YOLO download blocked:** download the weights manually and point `YOLO_MODEL` at the file.
