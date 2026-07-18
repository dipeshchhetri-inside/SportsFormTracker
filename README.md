# SportsFormTracker

Tracks form of athletes playing sports.

## ACL Form Coach

A quick browser-based AI demo for ACL rehab form tracking. It uses a Hugging
Face Transformers.js-compatible YOLOv8 pose model (`Xenova/yolov8n-pose`) to
read body keypoints from the webcam and overlays a color-coded exoskeleton:

- Green: good form
- Yellow: slightly off
- Red: way off

## Rehab Exercise List

- Bodyweight squat
- Single-leg balance
- Step-down
- Terminal knee extension
- Glute bridge

## Run Locally

Because the browser needs camera permissions, serve the folder over localhost:

```bash
python3 -m http.server 5173
```

Then open `http://localhost:5173`.

The model is loaded in-browser from Hugging Face through Transformers.js. If the
model cannot load, the app falls back to a demo skeleton so the form scoring UI
can still be shown during a presentation.

## Notes

This is a prototype and is not medical advice. The scoring rules are simple
geometry checks meant to demonstrate the idea, not diagnose injury risk.
