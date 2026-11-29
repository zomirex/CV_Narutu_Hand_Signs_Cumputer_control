"""Finger-driven mouse control (cursor / click / drag / scroll).

All ``pyautogui`` access is guarded: on systems where pyautogui cannot run
(headless Linux, missing dependency, no display server) the controller
simply disables itself instead of crashing the app.
"""

import logging

from ..detection.one_euro import OneEuroFilter

try:
    import pyautogui

    pyautogui.PAUSE = 0.0     # we pace ourselves; no artificial delays
    pyautogui.FAILSAFE = True  # slam cursor into a screen corner to abort
    _PYAUTOGUI_OK = True
except Exception:  # ImportError, KeyError('DISPLAY'), ...
    _PYAUTOGUI_OK = False

logger = logging.getLogger(__name__)


class FailsafeTriggered(Exception):
    """pyautogui failsafe tripped (cursor in a screen corner) — stop cleanly."""


class MouseController:
    def __init__(self, cfg):
        self._cfg = cfg
        self.available = False
        if not cfg.enabled:
            logger.info("Mouse control disabled by config.")
        elif not _PYAUTOGUI_OK:
            logger.warning("pyautogui not usable on this system — mouse control disabled.")
        else:
            try:
                self._screen_w, self._screen_h = pyautogui.size()
                self.available = True
                logger.info(
                    "Mouse control active (screen %sx%s).", self._screen_w, self._screen_h
                )
            except Exception as exc:
                logger.warning("Could not query screen size (%s) — mouse control disabled.", exc)

        self._fx = OneEuroFilter(min_cutoff=cfg.min_cutoff, beta=cfg.beta)
        self._fy = OneEuroFilter(min_cutoff=cfg.min_cutoff, beta=cfg.beta)
        self._button_down = False
        self._scroll_accum = 0.0

    # -- cursor ---------------------------------------------------------
    def move(self, nx, ny, timestamp=None):
        """Move the cursor. ``nx``/``ny`` are normalized [0,1] camera coords."""
        if not self.available:
            return
        margin = self._cfg.frame_margin
        span = 1.0 - 2.0 * margin
        if span <= 0.0:
            margin, span = 0.0, 1.0
        cx = min(max((nx - margin) / span, 0.0), 1.0)
        cy = min(max((ny - margin) / span, 0.0), 1.0)
        sx = self._fx(cx, timestamp)
        sy = self._fy(cy, timestamp)
        try:
            pyautogui.moveTo(int(sx * (self._screen_w - 1)), int(sy * (self._screen_h - 1)))
        except pyautogui.FailSafeException as exc:
            raise FailsafeTriggered() from exc

    # -- buttons --------------------------------------------------------
    def press_button(self):
        if self.available and not self._button_down:
            try:
                pyautogui.mouseDown()
            except pyautogui.FailSafeException as exc:
                raise FailsafeTriggered() from exc
            self._button_down = True

    def release_button(self):
        if self.available and self._button_down:
            try:
                pyautogui.mouseUp()
            except pyautogui.FailSafeException as exc:
                raise FailsafeTriggered() from exc
            self._button_down = False

    @property
    def button_down(self):
        return self._button_down

    # -- scroll -----------------------------------------------------------
    def scroll_by(self, dy_pixels):
        """Scroll by vertical hand motion. Positive dy = hand moved down.

        Fractional scroll clicks are accumulated so slow motions still add up.
        """
        if not self.available or dy_pixels == 0.0:
            return
        self._scroll_accum += dy_pixels * self._cfg.scroll_gain
        clicks = int(self._scroll_accum)
        if clicks != 0:
            self._scroll_accum -= clicks
            try:
                pyautogui.scroll(-clicks)  # positive = scroll up
            except pyautogui.FailSafeException as exc:
                raise FailsafeTriggered() from exc

    # -- lifecycle --------------------------------------------------------
    def reset(self):
        """Release the button (if held) and forget smoothing history."""
        try:
            self.release_button()
        except FailsafeTriggered:
            logger.warning("Failsafe hit while releasing the mouse button.")
        self._button_down = False
        self._scroll_accum = 0.0
        self._fx.reset()
        self._fy.reset()
