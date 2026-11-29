"""Debounced gesture classification on top of finger states.

Two mechanisms keep gestures stable:

* **Pinch hysteresis** — the pinch distance (normalized by hand size) must
  drop below ``pinch_on`` to engage and rise above ``pinch_off`` to
  disengage, so the pinch state never flickers at the threshold.
* **Label debounce** — a raw gesture must repeat ``stable_frames`` frames
  in a row before it is emitted as the stable gesture, which suppresses
  single-frame classification noise.
"""

from dataclasses import dataclass
from enum import Enum

from .geometry import pinch_ratio


class Gesture(str, Enum):
    NONE = "None"
    FIST = "Fist"
    POINT = "Point"          # index finger only
    PEACE = "Peace"          # index + middle
    PINCH = "Pinch"          # thumb + index touching
    OPEN_PALM = "Open Palm"  # all five fingers


@dataclass
class GestureResult:
    stable: Gesture     # debounced gesture — safe to act on
    raw: Gesture        # gesture of the current frame only
    pinch_active: bool  # pinch state after hysteresis


class GestureClassifier:
    def __init__(self, stable_frames=3, pinch_on=0.32, pinch_off=0.50):
        stable_frames = int(stable_frames)
        if stable_frames < 1:
            raise ValueError("stable_frames must be >= 1")
        pinch_on, pinch_off = float(pinch_on), float(pinch_off)
        if not 0.0 < pinch_on < pinch_off:
            raise ValueError("pinch thresholds must satisfy 0 < pinch_on < pinch_off")
        self._stable_frames = stable_frames
        self._pinch_on = pinch_on
        self._pinch_off = pinch_off
        self.reset()

    def reset(self):
        self._pinch = False
        self._raw = Gesture.NONE
        self._stable = Gesture.NONE
        self._count = 0

    def classify(self, pts, finger_states):
        """Classify one frame. ``pts`` are landmarks, ``finger_states`` the
        output of :class:`~app.detection.finger_state.FingerStateEstimator`."""
        ratio = pinch_ratio(pts)
        if self._pinch:
            if ratio > self._pinch_off:
                self._pinch = False
        elif ratio < self._pinch_on:
            self._pinch = True

        raw = self._raw_label(finger_states)
        if raw == self._raw:
            self._count += 1
        else:
            self._raw = raw
            self._count = 1
        if self._count >= self._stable_frames:
            self._stable = raw
        return GestureResult(self._stable, raw, self._pinch)

    def _raw_label(self, f):
        others_up = f["middle"] or f["ring"] or f["pinky"]
        if self._pinch and not others_up:
            return Gesture.PINCH
        if not (f["thumb"] or f["index"] or f["middle"] or f["ring"] or f["pinky"]):
            return Gesture.FIST
        if f["index"] and f["middle"] and not f["ring"] and not f["pinky"]:
            return Gesture.PEACE
        if f["index"] and not others_up:
            return Gesture.POINT
        if all(f.values()):
            return Gesture.OPEN_PALM
        return Gesture.NONE
