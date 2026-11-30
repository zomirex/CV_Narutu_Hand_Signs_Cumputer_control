"""Record a pose held for a few seconds and derive thresholds from it.

The recorder is deliberately decoupled from the camera: it only consumes
landmark arrays, so every line of threshold math here is unit-testable
with synthetic hands.
"""

from __future__ import annotations

import time

from ..detection.geometry import FINGERS, extension_angles, pinch_ratio


def _trimmed_min_max(values, trim: float = 0.10) -> tuple:
    """Min/max after dropping ``trim`` fraction of outliers from each end."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        raise ValueError("no samples to measure")
    k = int(n * trim)
    if k > 0 and n - 2 * k >= 2:
        vals = vals[k: n - k]
    return vals[0], vals[-1]


class CalibrationRecorder:
    """Collects per-frame angle samples while the user holds a pose.

    Usage inside the video loop::

        rec = CalibrationRecorder(hold_seconds=3.0)
        rec.start(now)
        ...
        rec.feed(hand_points, now)          # every frame
        if rec.finished(now):
            stats = rec.result()           # per-finger min/max + pinch

    Outliers (detection glitches) are trimmed before min/max so a single
    bad frame cannot distort the calibration.
    """

    def __init__(self, hold_seconds: float = 3.0, min_samples: int = 15, trim: float = 0.10):
        hold_seconds = float(hold_seconds)
        min_samples = int(min_samples)
        trim = float(trim)
        if hold_seconds <= 0.0:
            raise ValueError("hold_seconds must be > 0")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        if not 0.0 <= trim < 0.5:
            raise ValueError("trim must be within [0, 0.5)")
        self.hold_seconds = hold_seconds
        self.min_samples = min_samples
        self.trim = trim
        self._t0 = None
        self._angle_rows = []    # one {finger: angle} dict per frame
        self._pinch_values = []  # one pinch ratio per frame

    # -- lifecycle ------------------------------------------------------
    def start(self, now: float | None = None) -> None:
        self._t0 = time.monotonic() if now is None else float(now)
        self._angle_rows = []
        self._pinch_values = []

    def feed(self, pts, now: float | None = None) -> None:
        """Record one frame of landmarks."""
        if self._t0 is None:
            self.start(now)
        self._angle_rows.append(extension_angles(pts))
        self._pinch_values.append(pinch_ratio(pts))

    # -- progress ---------------------------------------------------------
    @property
    def sample_count(self) -> int:
        return len(self._angle_rows)

    def elapsed(self, now: float | None = None) -> float:
        if self._t0 is None:
            return 0.0
        now = time.monotonic() if now is None else float(now)
        return max(0.0, now - self._t0)

    def progress(self, now: float | None = None) -> float:
        if self._t0 is None:
            return 0.0
        return min(1.0, self.elapsed(now) / self.hold_seconds)

    def finished(self, now: float | None = None) -> bool:
        return self.elapsed(now) >= self.hold_seconds and self.sample_count >= self.min_samples

    # -- results ----------------------------------------------------------
    def result(self) -> dict:
        """``{"fingers": {name: {"min", "max"}}, "pinch": {"min", "max"}}``."""
        if not self._angle_rows:
            raise ValueError("no samples recorded yet")
        fingers = {}
        for name in FINGERS:
            lo, hi = _trimmed_min_max([row[name] for row in self._angle_rows], self.trim)
            fingers[name] = {"min": lo, "max": hi}
        plo, phi = _trimmed_min_max(self._pinch_values, self.trim)
        return {"fingers": fingers, "pinch": {"min": plo, "max": phi}}

    def pattern(self, on_thresholds: dict, majority: float = 0.6) -> dict:
        """Finger-extension pattern by majority vote across the frames.

        A finger counts as extended when its angle is at or above the given
        on-threshold in at least ``majority`` of the recorded frames.
        """
        n = len(self._angle_rows)
        if n == 0:
            raise ValueError("no samples recorded yet")
        return {
            name: (
                sum(1 for row in self._angle_rows if row[name] >= on_thresholds.get(name, 150.0))
                / n
            ) >= majority
            for name in FINGERS
        }

    def windows(self, margin_deg: float = 10.0) -> dict:
        """Per-finger ``[lo, hi]`` angle window around the recorded pose."""
        fingers = self.result()["fingers"]
        return {
            name: [stats["min"] - margin_deg, stats["max"] + margin_deg]
            for name, stats in fingers.items()
        }


# ----------------------------------------------------------------------
# threshold derivation — pure functions, unit-testable
# ----------------------------------------------------------------------
def derive_finger_thresholds(open_stats: dict, closed_stats: dict,
                             margin_deg: float = 10.0) -> tuple:
    """Schmitt (on, off) thresholds for ONE finger from recorded stats.

    ``on``  drops just below the smallest extended angle so a fully opened
    finger always engages; ``off`` sits just above the largest folded angle
    so a closed finger always releases. When the recorded ranges overlap
    (stiff hands, partial folds) the margins are dropped, and if they still
    overlap the finger is left uncalibrated — ``(None, None)`` — so the
    global default keeps being used for it.
    """
    on = float(open_stats["min"]) - margin_deg
    off = float(closed_stats["max"]) + margin_deg
    if not off < on:                       # overlapping — retry without margins
        on = float(open_stats["min"])
        off = float(closed_stats["max"])
        if not off < on:                    # genuinely ambiguous finger
            return None, None
    on = min(max(on, 60.0), 179.0)
    off = min(max(off, 1.0), on - 1.0)
    return on, off


def derive_pinch_thresholds(closed_stats: dict, open_stats: dict,
                            margin: float = 0.06) -> tuple:
    """(on, off) pinch-ratio thresholds from recorded closed/open stats.

    Same safety logic as :func:`derive_finger_thresholds`: margins first,
    then without margins, else ``(None, None)``.
    """
    on = float(closed_stats["max"]) + margin
    off = float(open_stats["min"]) - margin
    if not 0.0 < on < off:
        on = float(closed_stats["max"])
        off = float(open_stats["min"])
        if not 0.0 < on < off:
            return None, None
    on = min(max(on, 0.02), 0.90)
    off = max(off, on + 0.02)
    return on, off
