"""Per-finger open/closed detection with hysteresis (Schmitt trigger).

A plain threshold makes the finger state flicker whenever the joint angle
hovers around it. Two thresholds (open at >= on, closed at <= off) remove
that flicker completely; between them the previous state is kept.

Each finger can additionally carry its **own** (on, off) pair — recorded
for the user's hand in Settings mode — while the others keep the global
default. That per-user normalization is what makes the general gestures
(Fist, Open Palm, …) work reliably on stiff or unusually mobile hands.
"""

from .geometry import FINGERS, extension_angles


class FingerStateEstimator:
    def __init__(self, extend_on_deg=150.0, extend_off_deg=120.0, per_finger=None):
        extend_on_deg = float(extend_on_deg)
        extend_off_deg = float(extend_off_deg)
        if not extend_off_deg < extend_on_deg:
            raise ValueError("extend_off_deg must be smaller than extend_on_deg")
        self._on = extend_on_deg
        self._off = extend_off_deg
        # optional per-finger (on, off) overrides from a user profile
        self._per = {}
        for name, pair in (per_finger or {}).items():
            on, off = float(pair[0]), float(pair[1])
            if not off < on:
                raise ValueError(f"per-finger thresholds for '{name}' must satisfy off < on")
            self._per[name] = (on, off)
        self.reset()

    def reset(self):
        self.state = {name: False for name in FINGERS}

    def update(self, pts):
        """Feed one frame of landmarks; return a copy of the current states."""
        for name, angle in extension_angles(pts).items():
            on, off = self._per.get(name, (self._on, self._off))
            if angle >= on:
                self.state[name] = True
            elif angle <= off:
                self.state[name] = False
            # else: inside the hysteresis band — keep the previous state.
        return dict(self.state)
