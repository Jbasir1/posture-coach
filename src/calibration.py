"""
Startup calibration for a front-facing camera.

From the front, slouching barely changes the neck/torso angles, so we record
how high the head sits above the shoulders while the user sits up straight,
and classify() compares later frames with that baseline.
"""

from statistics import median

SETTLE_SECONDS = 2.0  # time to sit up before we start measuring
SAMPLE_SECONDS = 3.0


class Calibrator:
    def __init__(self) -> None:
        self.done = False
        self.baseline = None  # stays None for a side-on camera
        self._start = None
        self._samples = []

    def update(self, ratio: float | None, now: float) -> None:
        """Call once per usable frame with head_height_ratio()'s result."""
        if self._start is None:
            self._start = now
        elapsed = now - self._start
        if elapsed < SETTLE_SECONDS:
            return
        self._samples.append(ratio)
        if elapsed >= SETTLE_SECONDS + SAMPLE_SECONDS:
            front = [r for r in self._samples if r is not None]
            if len(front) > len(self._samples) / 2:
                self.baseline = median(front)
            self.done = True
