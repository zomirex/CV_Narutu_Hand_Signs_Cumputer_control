"""One-Euro filter (Casiez, Roussel & Vogel, CHI 2012).

An adaptive low-pass filter: heavy smoothing while the signal is slow
(remove jitter), light smoothing while it moves fast (keep responsiveness).
Perfect for pointer positions — far better than a plain moving average,
which is either laggy or jittery.
"""

import math
import time


class _LowPassFilter:
    def __init__(self):
        self.y = None

    def filter(self, x, alpha):
        if self.y is None:
            self.y = x
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y

    def reset(self):
        self.y = None


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("cutoffs must be positive")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x = _LowPassFilter()
        self._dx = _LowPassFilter()
        self._last_time = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value, timestamp=None):
        if timestamp is None:
            timestamp = time.monotonic()
        if self._last_time is None:
            dt = 1.0 / 30.0
        else:
            dt = max(timestamp - self._last_time, 1e-6)
        self._last_time = timestamp

        prev = self._x.y
        dx = 0.0 if prev is None else (value - prev) / dt
        edx = self._dx.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x.filter(value, self._alpha(cutoff, dt))

    def reset(self):
        self._x.reset()
        self._dx.reset()
        self._last_time = None
