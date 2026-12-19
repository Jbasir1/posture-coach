# Real Time Posture Coach

Edge-device posture monitor: webcam → MediaPipe Pose → posture classifier →
rolling-window evaluator → local alert. Runs entirely on-device, no cloud.

This repo currently implements the **Minimum Viable Result (MVR)** from the
proposal: a terminal app that prints "Good" / "Bad" posture at ~10fps using
an angle-threshold rule, and beeps after 10 straight seconds of bad posture.

## Status

- [x] MediaPipe Pose wired up to live webcam feed
- [x] Angle-threshold baseline classifier (torso + neck angle vs. vertical)
- [x] Rolling 10s window evaluator with 3s good-streak reset
- [x] Local beep alert
- [ ] Data collection (Week 7)
- [ ] Labeled dataset + feature extraction script (Week 7–8)
- [ ] Random Forest / MLP classifier trained on real data (Week 10)
- [ ] Latency profiling (Week 12)

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the pose model (about 6 MB, needed once):

```bash
mkdir -p models
curl -fL -o models/pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

## Run

```bash
python src/main.py
```

Sit up straight for the first 5 seconds while it calibrates. It detects whether
the camera is in front of you or at your side. From the front, it flags your head
dropping more than `HEAD_DROP_THRESHOLD_PCT` from the calibrated height. Restart
the app to recalibrate if you move the camera or your chair.

A preview window shows the pose skeleton and current status. Press `q` in
that window (or Ctrl+C in the terminal) to quit. Terminal output looks like:

```
[14:32:07] status=GOOD torso=  4.2 deg  neck=  8.1 deg  head_drop=   2%
[14:32:07] status=BAD  torso= 22.7 deg  neck= 31.4 deg  head_drop=  24%
>>> ALERT: sustained bad posture — sit up! <<<
```

## Project structure

```
posture-coach/
├── src/
│   ├── main.py                # capture loop, ties everything together
│   ├── posture_classifier.py  # angle-threshold baseline (MVR model)
│   ├── calibration.py         # startup baseline for front-facing cameras
│   ├── rolling_window.py      # 10s/70% rolling window + 3s reset (Wisdom layer)
│   └── alert.py                # cross-platform beep
├── requirements.txt
└── README.md
```

## Notes

- `pose_landmarker_lite.task` (`MODEL_PATH` in `main.py`) is MediaPipe's fastest pose model,
  which matters for the <15ms/frame latency target in the proposal.
- A frame is dropped rather than classified unless an ear and shoulder on the
  same side reach `MIN_LANDMARK_VISIBILITY`. This is
  Mitigation 1 for Risk 1 (noisy keypoints from bad lighting/angles). Hips are
  optional; without them the torso angle is skipped.
