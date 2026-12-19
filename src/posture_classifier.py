"""
Baseline heuristic posture classifier — this is the MVR's
"basic binary model based on torso angles," i.e. a threshold rule,
NOT the Random Forest / MLP that comes later (proposal Week 10).

We use MediaPipe Pose landmarks:
  - 11, 12 = left/right shoulder
  - 23, 24 = left/right hip
  - 7, 8   = left/right ear

Two angles, each measured from vertical (0 degrees = perfectly upright):
  1. Torso angle: hip-midpoint -> shoulder-midpoint, vs. vertical.
  2. Neck angle: shoulder-midpoint -> ear-midpoint, vs. vertical.

With a front-facing camera there is a third check: how far the head has
dropped toward the shoulders since calibration (see calibration.py).

If any value exceeds its threshold, posture is classified "Bad"
(this folds the proposal's "Slouched" and "Forward Head" classes into
one binary label, matching the MVR's binary scope).
"""

import math
from dataclasses import dataclass



LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_EAR, RIGHT_EAR = 7, 8


TORSO_ANGLE_THRESHOLD_DEG = 15.0
NECK_ANGLE_THRESHOLD_DEG = 25.0
HEAD_DROP_THRESHOLD_PCT = 15.0  # lower = more sensitive


MIN_LANDMARK_VISIBILITY = 0.5


@dataclass
class PostureResult:
    is_bad: bool
    torso_angle_deg: float | None  # None when hips are out of view
    neck_angle_deg: float
    low_confidence: bool
    head_drop_pct: float | None = None  # None unless calibrated and front-on


def _visible(*points) -> bool:
    return all(p.visibility >= MIN_LANDMARK_VISIBILITY for p in points)


def _center(points, aspect_ratio):
    """Average position. x is scaled by width/height because MediaPipe
    normalizes x and y separately, which would otherwise distort angles."""
    n = len(points)
    return (sum(p.x for p in points) / n * aspect_ratio,
            sum(p.y for p in points) / n)


def _angle_from_vertical_deg(top_point, bottom_point) -> float:
    """Angle between the vector (bottom -> top) and straight up, in degrees.
    0 = perfectly vertical/upright. Larger = more forward lean."""
    dx = top_point[0] - bottom_point[0]
    dy = bottom_point[1] - top_point[1]  
    angle_rad = math.atan2(abs(dx), abs(dy)) if dy != 0 else math.pi / 2
    return math.degrees(angle_rad)


def head_height_ratio(landmarks, aspect_ratio: float = 1.0) -> float | None:
    """Ear height above the shoulders, divided by shoulder width so that
    distance from the camera cancels out. None if not facing the camera."""
    ears = (landmarks[LEFT_EAR], landmarks[RIGHT_EAR])
    shoulders = (landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    if not _visible(*ears, *shoulders):
        return None
    width = abs(shoulders[0].x - shoulders[1].x) * aspect_ratio
    height = _center(shoulders, aspect_ratio)[1] - _center(ears, aspect_ratio)[1]
    # Side-on, the shoulders overlap and look narrower than the neck is tall.
    if width <= 0 or width < height:
        return None
    return height / width


def classify(landmarks, aspect_ratio: float = 1.0,
             baseline_ratio: float | None = None) -> PostureResult:
    """
    landmarks: one person's landmark list from MediaPipe PoseLandmarker,
    where each item has .x, .y, .z, .visibility.
    aspect_ratio: frame width / height.
    baseline_ratio: head_height_ratio() while upright, or None to skip that check.

    Needs an ear and shoulder on at least one side (a side-on camera hides
    the far side). Hips are optional: if they are out of view, as at a desk,
    only the neck angle is used and torso_angle_deg is None.
    """
    sides = [
        (landmarks[LEFT_EAR], landmarks[LEFT_SHOULDER], landmarks[LEFT_HIP]),
        (landmarks[RIGHT_EAR], landmarks[RIGHT_SHOULDER], landmarks[RIGHT_HIP]),
    ]
    sides = [side for side in sides if _visible(side[0], side[1])]
    if not sides:
        return PostureResult(is_bad=False, torso_angle_deg=None,
                             neck_angle_deg=0.0, low_confidence=True)

    ears, shoulders, hips = zip(*sides)
    shoulder = _center(shoulders, aspect_ratio)
    neck_angle = _angle_from_vertical_deg(_center(ears, aspect_ratio), shoulder)

    torso_angle = None
    if _visible(*hips):
        torso_angle = _angle_from_vertical_deg(shoulder, _center(hips, aspect_ratio))

    head_drop = None
    ratio = head_height_ratio(landmarks, aspect_ratio)
    if baseline_ratio and ratio is not None:
        head_drop = (1 - ratio / baseline_ratio) * 100

    is_bad = (
        neck_angle > NECK_ANGLE_THRESHOLD_DEG
        or (torso_angle is not None and torso_angle > TORSO_ANGLE_THRESHOLD_DEG)
        or (head_drop is not None and head_drop > HEAD_DROP_THRESHOLD_PCT)
    )

    return PostureResult(
        is_bad=is_bad,
        torso_angle_deg=torso_angle,
        neck_angle_deg=neck_angle,
        low_confidence=False,
        head_drop_pct=head_drop,
    )
