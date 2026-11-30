"""Debounced gesture classification on top of finger states.

Three mechanisms keep gestures stable:

* **Pinch hysteresis** — the pinch distance (normalized by hand size) must
  drop below ``pinch_on`` to engage and rise above ``pinch_off`` to
  disengage, so the pinch state never flickers at the threshold.
* **Label debounce** — a raw gesture must repeat ``stable_frames`` frames
  in a row before it is emitted as the stable gesture, which suppresses
  single-frame classification noise.
* **Custom gestures** — user-recorded patterns (Settings mode) are matched
  against the live finger states; the built-in gestures always take
  priority, custom gestures fill the gaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .geometry import extension_angles, pinch_ratio


class Gesture(str, Enum):
    NONE = "None"
    FIST = "Fist"
    POINT = "Point"          # index finger only
    PEACE = "Peace"          # index + middle
    PINCH = "Pinch"          # thumb + index touching
    OPEN_PALM = "Open Palm"  # all five fingers
    CUSTOM = "Custom"        # user-recorded gesture (name in GestureResult)


@dataclass
class GestureResult:
    stable: Gesture          # debounced gesture — safe to act on
    raw: Gesture             # gesture of the current frame only
    pinch_active: bool       # pinch state after hysteresis
    custom: str | None = None  # name of the stable custom gesture, if any


class GestureClassifier:
    def __init__(self, stable_frames=3, pinch_on=0.32, pinch_off=0.50,
                 custom_patterns=None):
        stable_frames = int(stable_frames)
        if stable_frames < 1:
            raise ValueError("stable_frames must be >= 1")
        pinch_on, pinch_off = float(pinch_on), float(pinch_off)
        if not 0.0 < pinch_on < pinch_off:
            raise ValueError("pinch thresholds must satisfy 0 < pinch_on < pinch_off")
        self._stable_frames = stable_frames
        self._pinch_on = pinch_on
        self._pinch_off = pinch_off
        self.set_custom_patterns(custom_patterns)
        self.reset()

    # -- custom gestures --------------------------------------------------
    def set_custom_patterns(self, patterns) -> None:
        """(Re)install user-recorded gestures.

        Each item just needs ``.name``, ``.fingers`` (finger -> bool) and
        optional ``.angle_windows`` (finger -> [lo_deg, hi_deg]) — duck-typed
        so tests can pass simple stand-ins.
        """
        self._custom = list(patterns) if patterns else []

    def reset(self):
        self._pinch = False
        self._raw = Gesture.NONE
        self._raw_custom = None
        self._stable = Gesture.NONE
        self._stable_custom = None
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

        raw, raw_custom = self._raw_label(finger_states, pts)
        if raw == self._raw and raw_custom == self._raw_custom:
            self._count += 1
        else:
            self._raw = raw
            self._raw_custom = raw_custom
            self._count = 1
        if self._count >= self._stable_frames:
            self._stable = raw
            self._stable_custom = raw_custom
        custom = self._stable_custom if self._stable is Gesture.CUSTOM else None
        return GestureResult(self._stable, raw, self._pinch, custom)

    def _raw_label(self, f, pts=None):
        """(gesture, custom-name) of the current frame; built-ins first."""
        others_up = f["middle"] or f["ring"] or f["pinky"]
        if self._pinch and not others_up:
            return Gesture.PINCH, None
        if not (f["thumb"] or f["index"] or f["middle"] or f["ring"] or f["pinky"]):
            return Gesture.FIST, None
        if f["index"] and f["middle"] and not f["ring"] and not f["pinky"]:
            return Gesture.PEACE, None
        if f["index"] and not others_up:
            return Gesture.POINT, None
        if all(f.values()):
            return Gesture.OPEN_PALM, None
        for gesture in self._custom:
            name = self._match_custom(gesture, f, pts)
            if name is not None:
                return Gesture.CUSTOM, name
        return Gesture.NONE, None

    def _match_custom(self, gesture, f, pts):
        """Name of the custom gesture if it matches this frame, else None."""
        want = getattr(gesture, "fingers", None) or {}
        for finger, extended in want.items():
            if bool(f.get(finger)) != bool(extended):
                return None
        windows = getattr(gesture, "angle_windows", None)
        if windows and pts is not None:
            angles = extension_angles(pts)
            for finger, window in windows.items():
                if not window or len(window) != 2:
                    continue
                lo, hi = float(window[0]), float(window[1])
                angle = angles.get(finger)
                if angle is None or not (lo <= angle <= hi):
                    return None
        return getattr(gesture, "name", "?")
