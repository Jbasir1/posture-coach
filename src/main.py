"""
Real Time Posture Coach — Minimum Viable Result (proposal section 5).

A terminal app that reads the webcam, runs MediaPipe Pose, classifies
posture with a simple angle threshold (see posture_classifier.py), prints
"Good" / "Bad" at ~10fps, and beeps once posture has been bad for
10 straight seconds (see rolling_window.py).

Run:
    python src/main.py

Press 'q' in the preview window, or Ctrl+C in the terminal, to quit.
"""

import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from calibration import Calibrator
from posture_classifier import classify, head_height_ratio
from rolling_window import RollingWindowEvaluator
from alert import beep

TARGET_FPS = 10
FRAME_INTERVAL_SEC = 1.0 / TARGET_FPS

SHOW_PREVIEW_WINDOW = True

# "lite" is MediaPipe's fastest pose model (was model_complexity=0).
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_lite.task"


def main() -> None:
    if not MODEL_PATH.exists():
        print(f"ERROR: pose model not found at {MODEL_PATH}. "
              "See the Setup section of README.md for the download command.")
        return

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open webcam (index 0). "
              "Check camera permissions / that no other app is using it.")
        return

    evaluator = RollingWindowEvaluator(
        window_seconds=10.0,
        bad_fraction_threshold=0.70,
        reset_good_seconds=3.0,
    )

    print(f"Posture Coach running at target {TARGET_FPS} fps. Ctrl+C to quit.\n")

    calibrator = Calibrator()
    print("Calibrating: sit up straight for 5 seconds once you are in view.")

    last_tick = 0.0
    try:
        with vision.PoseLandmarker.create_from_options(options) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("WARNING: failed to read frame from webcam.")
                    break

                now = time.time()
                if now - last_tick < FRAME_INTERVAL_SEC:
                    # Throttle to ~10 fps so we don't burn CPU faster than needed.
                    if SHOW_PREVIEW_WINDOW:
                        # Keep the last annotated frame up so its text doesn't flicker.
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    continue
                last_tick = now

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                results = pose.detect_for_video(mp_image, int(time.monotonic() * 1000))

                status_text = "NO PERSON DETECTED"
                if results.pose_landmarks:
                    landmarks = results.pose_landmarks[0]  
                    aspect_ratio = frame.shape[1] / frame.shape[0]
                    posture = classify(landmarks, aspect_ratio, calibrator.baseline)

                    if posture.low_confidence:
                        status_text = "LOW CONFIDENCE (frame dropped)"
                        print(f"[{time.strftime('%H:%M:%S')}] {status_text}: "
                              "need an ear and shoulder in view")
                    elif not calibrator.done:
                        status_text = "CALIBRATING: SIT UP STRAIGHT"
                        calibrator.update(head_height_ratio(landmarks, aspect_ratio), now)
                        if calibrator.done:
                            view = "side" if calibrator.baseline is None else "front"
                            print(f"Calibrated: {view} view.\n")
                    else:
                        status_text = "BAD" if posture.is_bad else "GOOD"
                        fired = evaluator.update(posture.is_bad, now=now)
                        if fired:
                            print(">>> ALERT: sustained bad posture — sit up! <<<")
                            beep()

                        torso = posture.torso_angle_deg
                        torso_text = "  n/a    " if torso is None else f"{torso:5.1f} deg"
                        drop = posture.head_drop_pct
                        drop_text = "n/a" if drop is None else f"{drop:4.0f}%"
                        print(
                            f"[{time.strftime('%H:%M:%S')}] "
                            f"status={status_text:4s} "
                            f"torso={torso_text}  "
                            f"neck={posture.neck_angle_deg:5.1f} deg  "
                            f"head_drop={drop_text}"
                        )

                    if SHOW_PREVIEW_WINDOW:
                        vision.drawing_utils.draw_landmarks(
                            frame, landmarks,
                            vision.PoseLandmarksConnections.POSE_LANDMARKS,
                        )
                else:
                    print(f"[{time.strftime('%H:%M:%S')}] {status_text}")

                if SHOW_PREVIEW_WINDOW:
                    cv2.putText(
                        frame, status_text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
                    )
                    cv2.imshow("Posture Coach", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    except KeyboardInterrupt:
        print("\nStopping Posture Coach.")
    finally:
        cap.release()
        if SHOW_PREVIEW_WINDOW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main() 
